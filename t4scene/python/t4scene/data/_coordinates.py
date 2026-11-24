"""Coordinate operations for public Scene records, using column-vector transforms."""

from dataclasses import replace

import numpy as np

from .array_ops import is_tensor, to_numpy, torch
from .ego import planar_pose


def _stack(*values):
    if is_tensor(values[0]):
        return torch.stack(values, dim=-1)
    if any(np.ma.isMaskedArray(v) for v in values):
        return np.ma.stack(values, axis=-1)
    return np.stack(values, axis=-1)


def _matrix(*rows):
    return _stack(*(_stack(*row) for row in rows)).swapaxes(-1, -2)


def _paired(left, right, *, dtype=None):
    """Use the field's device and default floating dtype, preserving gradients."""
    if not (is_tensor(left) or is_tensor(right)):
        return np.asanyarray(left, dtype=dtype), np.asanyarray(right, dtype=dtype)
    tensor = left if is_tensor(left) else right
    if any(np.ma.isMaskedArray(v) and np.ma.getmaskarray(v).any() for v in (left, right)):
        # A masked NumPy field has no dense Torch equivalent. An anchor with a
        # live graph cannot cross into NumPy implicitly.
        if tensor.requires_grad:
            raise ValueError("masked NumPy geometry requires a fixed origin")
        return tuple(to_numpy(v, copy_arrays=False) for v in (left, right))
    if dtype is None:
        dtype = tensor.dtype if tensor.is_floating_point() else torch.float64
    return tuple(torch.as_tensor(v, dtype=dtype, device=tensor.device) for v in (left, right))


def _rigid_matmul(left, right):
    if is_tensor(left):
        device_type = left.device.type
        is_available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
        # Torch 2.1 predates the availability query and rejects other devices.
        can_autocast = (
            is_available(device_type)
            if is_available is not None
            else device_type in ("cpu", "cuda", "xpu", "ipu", "hpu", "xla")
        )
        if can_autocast:
            # Keep coordinates and rotation blocks at their working precision.
            with torch.autocast(device_type=device_type, enabled=False):
                return left @ right
    return left @ right


def _linear(values, matrix):
    values, matrix = _paired(values, matrix)
    if np.ma.isMaskedArray(values):
        mask = np.ma.getmaskarray(values)
        rotated = values.filled(0) @ matrix.T
        missing = (mask[..., None, :] & (np.abs(matrix) > 1e-12)).any(axis=-1)
        return np.ma.array(rotated, mask=missing)
    return _rigid_matmul(values, matrix.T)


def _join(*parts, axis=-1):
    if is_tensor(parts[0]):
        return torch.cat(parts, dim=axis)
    cat = np.ma.concatenate if any(np.ma.isMaskedArray(v) for v in parts) else np.concatenate
    return cat(parts, axis=axis)


def _homogeneous(axes, offset, *, bottom_mask=None):
    top = _join(axes, offset[..., None])
    shape = (*top.shape[:-2], 1, 4)
    if is_tensor(top):
        bottom = top.new_tensor([0, 0, 0, 1]).expand(shape)
    else:
        bottom = np.broadcast_to(np.array([0, 0, 0, 1], dtype=top.dtype), shape)
        if bottom_mask is not None:
            bottom = np.ma.array(bottom, mask=bottom_mask)
    return _join(top, bottom, axis=-2)


def _planar_matrix(pose):
    x, y, c, s = pose
    zero = c * 0
    one = zero + 1
    return _matrix(
        (c, -s, zero, x), (s, c, zero, y), (zero, zero, one, zero), (zero, zero, zero, one)
    )


def _floating_registration(origin):
    # Rigid transforms need signed arithmetic even for integer-valued source coordinates.
    if is_tensor(origin):
        return origin if origin.is_floating_point() else origin.to(dtype=torch.float64)
    origin = np.asanyarray(origin)
    return origin.astype(np.float64) if origin.dtype.kind in "biu" else origin


def _planar_registration(pose):
    if pose is None:
        return None
    x, y, yaw = planar_pose(_promote_half(_floating_registration(pose)))
    ops = torch if is_tensor(yaw) else np
    return _stack(x, y, ops.cos(yaw), ops.sin(yaw))


def _registration_parts(pose, origin=None):
    if pose is not None:
        if not is_tensor(pose):
            pose = np.asanyarray(pose)
        return _floating_registration(pose[:3, :3]), pose[:3, 3]
    if origin is None:
        raise ValueError("map_to_scene requires known map and Scene registrations")
    if not is_tensor(origin):
        origin = np.asanyarray(origin)
    pose = _planar_matrix(_floating_registration(origin))
    return pose[:3, :3], _join(origin[:2], origin[:1] * 0)


def _is_integral(value):
    if is_tensor(value):
        return not value.is_floating_point() and not value.is_complex()
    return value.dtype.kind in "biu"


def _integer_translation_words(value, axes):
    # The high and low 32 bits can each be subtracted exactly in signed int64,
    # even for mixed signed and unsigned inputs at the limits of their range.
    if is_tensor(value):
        signed = value.dtype.is_signed
        bits = value.to(device=axes.device, dtype=torch.int64)
    else:
        signed = value.dtype.kind == "i"
        bits = np.asarray(value, dtype=np.int64, order="C")
        if is_tensor(axes):
            bits = torch.as_tensor(bits, device=axes.device)
    mask = (1 << 32) - 1
    high = bits >> 32
    return high if signed else high & mask, bits & mask


def _registration_pair(left, right):
    """Choose one working precision for both inputs of a small rigid transform."""
    output_device = None
    if is_tensor(left) or is_tensor(right):
        tensor = left if is_tensor(left) else right
        wide = any(
            value.dtype in (np.dtype(np.float64), torch.float64) or _is_integral(value)
            for value in (left, right)
        )
        dtype = torch.float64 if wide else torch.float32
        if wide and tensor.device.type == "mps":
            # Metal has no float64. Round only the final result on the way back.
            output_device = tensor.device
            left, right = (value.cpu() if is_tensor(value) else value for value in (left, right))
    else:
        dtype = np.result_type(left.dtype, right.dtype, np.float32)
    left, right = _paired(left, right, dtype=dtype)
    return left, right, output_device


def relative_registration(scene, map_data):
    scene_axes, scene_position = _registration_parts(scene.global_origin_3d)
    map_axes, map_position = _registration_parts(map_data.global_origin_3d, map_data.global_origin)
    scene_axes, map_axes, output_device = _registration_pair(scene_axes, map_axes)
    if output_device is not None:
        scene_position, map_position = (
            value.cpu() if is_tensor(value) else value for value in (scene_position, map_position)
        )
    if _is_integral(scene_position) and _is_integral(map_position):
        scene_high, scene_low = _integer_translation_words(scene_position, scene_axes)
        map_high, map_low = _integer_translation_words(map_position, scene_axes)
        high = _floating_registration(map_high - scene_high)
        delta = high * (1 << 32) + (map_low - scene_low)
    else:
        scene_position, map_position = _paired(scene_position, map_position, dtype=scene_axes.dtype)
        delta = map_position - scene_position
    rotation = scene_axes.T
    axes = _rigid_matmul(rotation, map_axes)
    offset = _rigid_matmul(rotation, delta)
    zero = axes[0, 0] * 0
    result = _matrix(
        (*axes[0], offset[0]),
        (*axes[1], offset[1]),
        (*axes[2], offset[2]),
        (zero, zero, zero, zero + 1),
    )
    return result if output_device is None else result.float().to(output_device)


def _promote_half(value):
    if is_tensor(value):
        return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    return value.astype(np.float32) if getattr(value, "dtype", None) == np.float16 else value


def _subtract_origin(points, origin):
    if not is_tensor(points) and is_tensor(origin):
        origin = to_numpy(origin, copy_arrays=False)
    if _is_integral(points) and _is_integral(origin):
        points, origin = _floating_registration(points), _floating_registration(origin)
    if (
        is_tensor(points)
        and points.dtype == torch.float32
        and (origin.dtype == np.float64 or (is_tensor(origin) and origin.dtype == torch.float64))
    ):
        # Keep the wide origin's low bits without moving the point data to a wider
        # dtype or device. Metal does not support float64 point arrays.
        limit = np.finfo(np.float32).max
        bounded = origin.clip(-limit, limit)
        rounded = bounded.float() if is_tensor(bounded) else bounded.astype(np.float32)
        points, anchor = _paired(points, rounded)
        _, correction = _paired(points, origin - rounded)
        return (points - anchor) - correction
    points, origin = _paired(points, origin)
    return points - origin


def _rotate_xy(values, rotation, origin=None):
    xy = values[..., :2]
    if origin is not None:
        xy = _subtract_origin(xy, origin)
    return _join(_linear(xy, rotation[:2, :2]), values[..., 2:])


class _PlanarChange:
    def __init__(self, origin):
        origin = origin if is_tensor(origin) else np.asanyarray(origin)
        if origin.shape != (3,) or (
            np.ma.isMaskedArray(origin) and np.ma.getmaskarray(origin).any()
        ):
            raise ValueError("origin must contain known x, y and yaw")
        ops = torch if is_tensor(origin) else np
        if not ops.isfinite(origin).all():
            raise ValueError("origin must contain finite x, y and yaw")
        origin = _promote_half(origin)
        self.origin = origin
        self._double_precision = None
        x, y, self.yaw = origin
        if _is_integral(origin):
            self.yaw = self.yaw.float() if is_tensor(origin) else np.float64(self.yaw)
        c, s = ops.cos(self.yaw), ops.sin(self.yaw)
        self.to_old = _planar_matrix((x, y, c, s))
        # Left quaternion product by the yaw rotation from old axes to new.
        a, b = ops.cos(self.yaw / 2), ops.sin(self.yaw / 2)
        z = b * 0
        self.quaternion = _matrix((a, b, z, z), (-b, a, z, z), (z, z, a, -b), (z, z, b, a))

    def in_double_precision(self):
        # Compute from the origin to preserve precision in the rotated translation.
        if self._double_precision is None:
            if is_tensor(self.origin):
                origin = self.origin.to(dtype=torch.float64)
            else:
                origin = self.origin.astype(
                    np.result_type(self.origin.dtype, np.float64), copy=False
                )
            if origin is self.origin:
                return self
            self._double_precision = _PlanarChange(origin)
        return self._double_precision

    def for_field(self, values):
        if getattr(values, "dtype", None) == np.float64 or (
            is_tensor(values) and values.dtype == torch.float64
        ):
            return self.in_double_precision()
        return self

    def to_new(self):
        x, y = self.origin[:2]
        c, s = self.to_old[0, 0], self.to_old[1, 0]
        return _planar_matrix((-c * x - s * y, s * x - c * y, c, -s))

    def xy(self, values, *, point=False):
        if values is None:
            return None
        values = _promote_half(values)
        change = self.for_field(values)
        values, rotation = _paired(values, change.to_old[:2, :2].T)
        return _rotate_xy(values, rotation, change.origin[:2] if point else None)

    def poses(self, values):
        if values is None:
            return None
        values = _promote_half(values)
        change = self.for_field(values)
        values, rotation = _paired(values, change.to_old[:3, :3].T)
        axes = _linear(values[..., :3, :3].swapaxes(-1, -2), rotation).swapaxes(-1, -2)
        if np.ma.isMaskedArray(axes):
            # The data contract represents an unknown rotation as one missing block.
            axes.mask[...] = axes.mask.any(axis=(-2, -1), keepdims=True)
        offset = _rotate_xy(values[..., :3, 3], rotation, change.origin[:2])
        bottom_mask = (
            np.ma.getmaskarray(values[..., 3:, :]) if np.ma.isMaskedArray(values) else None
        )
        return _homogeneous(axes, offset, bottom_mask=bottom_mask)

    def registration(self, values):
        if values is None:
            return None
        if not is_tensor(values):
            values = np.asanyarray(values)
        old, origin, output_device = _registration_pair(values, self.origin)
        change = self.to_old
        if origin is not self.origin:
            x, y, yaw = origin
            ops = torch if is_tensor(origin) else np
            change = _planar_matrix((x, y, ops.cos(yaw), ops.sin(yaw)))
        rotation = old[:3, :3]
        axes = _rigid_matmul(rotation, change[:3, :3])
        offset = _rigid_matmul(rotation, change[:3, 3]) + old[:3, 3]
        result = _homogeneous(axes, offset)
        return result if output_device is None else result.float().to(output_device)

    def objects(self, group):
        headings = group.headings
        if headings is not None:
            headings, yaw = _paired(headings, self.for_field(headings).yaw)
            headings = (headings - yaw + np.pi) % (2 * np.pi) - np.pi
        orientations = _promote_half(group.orientations)
        changes = dict(
            positions=self.xy(group.positions, point=True),
            headings=headings,
            velocities=self.xy(group.velocities),
            accelerations=self.xy(group.accelerations),
            orientations=None
            if orientations is None
            else _linear(orientations, self.for_field(orientations).quaternion),
        )
        if hasattr(group, "vertices"):
            changes["vertices"] = self.xy(group.vertices, point=True)
        return replace(group, **changes)


def reanchor(scene, origin, reanchor_model_data):
    if origin is None:
        ego = scene.ego
        i = scene.current_index
        if (
            ego is None
            or ego.poses_3d is None
            or (ego.available is not None and not ego.available[i])
        ):
            raise ValueError("reanchor requires an origin or a known current ego pose")
        origin = planar_pose(_promote_half(ego.poses_3d[i]))
    change = _PlanarChange(origin)
    model_data = scene.model_data
    if model_data and reanchor_model_data is None:
        raise ValueError("nonempty model_data requires a reanchor_model_data callback")
    ego = scene.ego
    if ego is not None:
        ego = replace(
            ego,
            poses_3d=change.poses(ego.poses_3d),
            velocities_3d=change.xy(ego.velocities_3d),
            accelerations_3d=change.xy(ego.accelerations_3d),
            angular_velocities_3d=change.xy(ego.angular_velocities_3d),
        )
    annotations = scene.annotations
    if annotations is not None:
        groups = {name: change.objects(group) for name, group in annotations.values.iter_groups()}
        annotations = replace(annotations, values=replace(annotations.values, **groups))
    registration = change.registration(scene.global_origin_3d)
    if model_data:
        model_data = reanchor_model_data(model_data, change.in_double_precision().to_new())
    return replace(
        scene,
        ego=ego,
        annotations=annotations,
        goal_poses_3d=change.poses(scene.goal_poses_3d),
        global_origin_3d=registration,
        model_data=model_data,
    )
