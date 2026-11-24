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


def _paired(left, right):
    """Use the field's device and floating dtype, preserving differentiable operands."""
    if not (is_tensor(left) or is_tensor(right)):
        return np.asanyarray(left), np.asanyarray(right)
    tensor = left if is_tensor(left) else right
    if any(np.ma.isMaskedArray(v) and np.ma.getmaskarray(v).any() for v in (left, right)):
        # A masked NumPy field has no dense Torch equivalent. An anchor with a
        # live graph cannot cross into NumPy implicitly.
        if tensor.requires_grad:
            raise ValueError("masked NumPy geometry requires a fixed origin")
        return tuple(to_numpy(v, copy_arrays=False) for v in (left, right))
    dtype = tensor.dtype if tensor.is_floating_point() else torch.float64
    return tuple(torch.as_tensor(v, dtype=dtype, device=tensor.device) for v in (left, right))


def _linear(values, matrix):
    values, matrix = _paired(values, matrix)
    if np.ma.isMaskedArray(values):
        mask = np.ma.getmaskarray(values)
        rotated = values.filled(0) @ matrix.T
        missing = (mask[..., None, :] & (np.abs(matrix) > 1e-12)).any(axis=-1)
        return np.ma.array(rotated, mask=missing)
    return values @ matrix.T


def _join(*parts):
    if is_tensor(parts[0]):
        return torch.cat(parts, dim=-1)
    cat = np.ma.concatenate if any(np.ma.isMaskedArray(v) for v in parts) else np.concatenate
    return cat(parts, axis=-1)


def _transform_xy(values, transform, *, point):
    xy = _linear(values[..., :2], transform[:2, :2])
    return xy + transform[:2, 3] if point else xy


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


def _registration_parts(record):
    if record.global_origin_3d is not None:
        pose = record.global_origin_3d
        if not is_tensor(pose):
            pose = np.asanyarray(pose)
        return _floating_registration(pose[:3, :3]), pose[:3, 3]
    origin = record.global_origin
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


def relative_registration(scene, map_data):
    scene_axes, scene_position = _registration_parts(scene)
    map_axes, map_position = _registration_parts(map_data)
    scene_axes, map_axes = _paired(scene_axes, map_axes)
    if _is_integral(scene_position) and _is_integral(map_position):
        scene_high, scene_low = _integer_translation_words(scene_position, scene_axes)
        map_high, map_low = _integer_translation_words(map_position, scene_axes)
        high = _floating_registration(map_high - scene_high)
        delta = high * (1 << 32) + (map_low - scene_low)
    else:
        scene_position, map_position = _paired(scene_position, map_position)
        delta = map_position - scene_position
    rotation = scene_axes.T
    axes = rotation @ map_axes
    offset = rotation @ delta
    zero = axes[0, 0] * 0
    return _matrix(
        (*axes[0], offset[0]),
        (*axes[1], offset[1]),
        (*axes[2], offset[2]),
        (zero, zero, zero, zero + 1),
    )


def _promote_half(value):
    if is_tensor(value):
        return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    return value.astype(np.float32) if getattr(value, "dtype", None) == np.float16 else value


def _correct_heading_roundoff(heading, tolerance):
    if is_tensor(heading):
        length = torch.linalg.vector_norm(heading, dim=-1)
        error = (length - 1).abs()
        scale = torch.where((error > 0) & (error <= tolerance), length, 1)
    else:
        length = np.hypot(heading[..., 0], heading[..., 1])
        error = np.abs(length - 1)
        near_unit = np.ma.filled((error > 0) & (error <= tolerance), False)
        scale = np.where(near_unit, np.ma.getdata(length), 1)
    return heading / scale[..., None]


def _rotate_planar(values, rotation):
    if is_tensor(values):
        # Autocast can narrow matmul operands and invalidate a unit heading.
        return (values[..., None, :] * rotation).sum(dim=-1)
    return _linear(values, rotation)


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
        c, s = ops.cos(self.yaw), ops.sin(self.yaw)
        self.to_old = _planar_matrix((x, y, c, s))
        self.to_new = _planar_matrix((-c * x - s * y, s * x - c * y, c, -s))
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

    def xy(self, values, *, point=False):
        if values is None:
            return None
        values, transform = _paired(values, self.for_field(values).to_new)
        xy = _transform_xy(values, transform, point=point)
        return _join(xy, values[..., 2:])

    def planar_poses(self, values):
        if values is None:
            return None
        source = values if is_tensor(values) else np.asanyarray(values)
        working = _promote_half(source)
        # Select a backend and dtype for the entire field. A mask confined to
        # position or heading still requires a NumPy result for both halves.
        values, transform = _paired(working, self.for_field(working).to_new)
        heading = values[..., 2:]
        if working is not source:
            # Correct only rounding expected from the original storage dtype.
            info = torch.finfo(source.dtype) if is_tensor(source) else np.finfo(source.dtype)
            heading = _correct_heading_roundoff(heading, info.eps)
        rotation = transform[:2, :2]
        return _join(
            _rotate_planar(values[..., :2], rotation) + transform[:2, 3],
            _rotate_planar(heading, rotation),
        )

    def poses(self, values):
        if values is None:
            return None
        result = _linear(values.swapaxes(-1, -2), self.for_field(values).to_new).swapaxes(-1, -2)
        if np.ma.isMaskedArray(result):
            # The data contract represents an unknown rotation as one missing block.
            rotation = result.mask[..., :3, :3]
            rotation[...] = rotation.any(axis=(-2, -1), keepdims=True)
        return result

    def objects(self, group):
        headings = group.headings
        if headings is not None:
            headings, yaw = _paired(headings, self.for_field(headings).yaw)
            headings = (headings - yaw + np.pi) % (2 * np.pi) - np.pi
        changes = dict(
            positions=self.xy(group.positions, point=True),
            headings=headings,
            velocities=self.xy(group.velocities),
            accelerations=self.xy(group.accelerations),
            orientations=None
            if group.orientations is None
            else _linear(group.orientations, self.for_field(group.orientations).quaternion),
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
        origin = planar_pose(ego.poses_3d[i])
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
    goal = change.planar_poses(scene.goal_poses)
    reg = scene.global_origin
    if reg is not None:
        old, new = _paired(
            _planar_matrix(_floating_registration(reg)), change.for_field(reg).to_old
        )
        result = old @ new
        reg = _stack(result[0, 3], result[1, 3], result[0, 0], result[1, 0])
    reg3 = scene.global_origin_3d
    if reg3 is not None:
        old, new = _paired(reg3, change.for_field(reg3).to_old)
        reg3 = old @ new
    if model_data:
        model_data = reanchor_model_data(model_data, change.in_double_precision().to_new)
    return replace(
        scene,
        ego=ego,
        annotations=annotations,
        goal_poses=goal,
        goal_poses_3d=change.poses(scene.goal_poses_3d),
        global_origin=reg,
        global_origin_3d=reg3,
        model_data=model_data,
    )
