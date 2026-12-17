"""Coordinate operations for public Scene records, using column-vector transforms."""

from dataclasses import replace

import numpy as np

from .array_ops import (
    geometry_array,
    geometry_pair,
    is_tensor,
    planar_origin,
    rigid_matmul,
    rotate_components,
    to_numpy,
    torch,
    world_geometry,
)
from .ego import _covariance_tolerance, _shifted_covariance_is_positive, planar_pose


def _stack(*values):
    if is_tensor(values[0]):
        return torch.stack(values, dim=-1)
    if any(np.ma.isMaskedArray(v) for v in values):
        return np.ma.stack(values, axis=-1)
    return np.stack(values, axis=-1)


def _matrix(*rows):
    return _stack(*(_stack(*row) for row in rows)).swapaxes(-1, -2)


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


def _planar_matrix(origin):
    x, y, yaw = origin
    ops = torch if is_tensor(origin) else np
    c, s = ops.cos(yaw), ops.sin(yaw)
    zero = c * 0
    one = zero + 1
    return _matrix(
        (c, -s, zero, x), (s, c, zero, y), (zero, zero, one, zero), (zero, zero, zero, one)
    )


def _registration_parts(pose, origin=None):
    if pose is not None:
        pose = pose if is_tensor(pose) else np.asanyarray(pose)
        return pose[:3, :3], pose[:3, 3]
    if origin is None:
        raise ValueError("map_to_scene requires known map and Scene registrations")
    origin = origin if is_tensor(origin) else np.asanyarray(origin)
    pose = _planar_matrix(world_geometry(origin))
    return pose[:3, :3], _join(origin[:2], origin[:1] * 0)


def _is_integral(value):
    if is_tensor(value):
        return not value.is_floating_point() and not value.is_complex()
    return value.dtype.kind in "biu"


def _is_float32_or_narrower(value):
    if is_tensor(value):
        return value.is_floating_point() and value.element_size() <= 4
    return value.dtype.kind == "f" and value.dtype.itemsize <= 4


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
    scene_axes, scene_position = _registration_parts(scene.global_origin_3d)
    map_axes, map_position = _registration_parts(map_data.global_origin_3d, map_data.global_origin)
    registrations = (scene_position, map_position)
    scene_axes, map_axes = geometry_pair(world_geometry(scene_axes), world_geometry(map_axes))
    if _is_integral(scene_position) and _is_integral(map_position):
        scene_high, scene_low = _integer_translation_words(scene_position, scene_axes)
        map_high, map_low = _integer_translation_words(map_position, scene_axes)
        high = world_geometry(map_high - scene_high)
        delta = high * (1 << 32) + (map_low - scene_low)
    else:
        scene_position, map_position = geometry_pair(
            world_geometry(scene_position), world_geometry(map_position)
        )
        delta = map_position - scene_position
    rotation = scene_axes.T
    axes = rigid_matmul(rotation, map_axes)
    offset = rigid_matmul(rotation, delta)
    result = _homogeneous(axes, offset)
    # Narrow only the relative transform, after subtracting the world origins.
    for position in registrations:
        if is_tensor(position) and position.device.type == "mps":
            return result.float().to(position.device)
    if all(_is_float32_or_narrower(position) for position in registrations):
        return result.float() if is_tensor(result) else result.astype(np.float32)
    return result


def _subtract_origin(points, origin):
    if not is_tensor(points):
        origin = to_numpy(origin, copy_arrays=False) if is_tensor(origin) else origin
        return points - origin
    if points.dtype == torch.float32:
        # Keep the wide origin's low bits without moving the point data to a wider
        # dtype or device.
        limit = np.finfo(np.float32).max
        bounded = origin.clip(-limit, limit)
        rounded = bounded.float() if is_tensor(bounded) else bounded.astype(np.float32)
        points, anchor = geometry_pair(points, rounded)
        _, correction = geometry_pair(points, origin - rounded)
        return (points - anchor) - correction
    points, origin = geometry_pair(points, origin)
    return points - origin


def _rotate_xy(values, rotation, origin=None):
    xy = values[..., :2]
    if origin is not None:
        xy = _subtract_origin(xy, origin)
    return _join(rotate_components(xy, rotation[:2, :2]), values[..., 2:])


def _rotate_pose_rows(values, rotation, origin, mask):
    poses = np.array(values.filled(0), dtype=np.result_type(values, rotation), copy=True)
    # Planar translation preserves height. Unavailable ego rows can store
    # nonfinite heights even when their component masks are clear.
    xy = poses[..., :2, 3]
    np.subtract(xy, origin[:2], out=xy, where=~mask[..., :2, 3])
    xy[...] = (rotation[:2, :2] @ xy[..., None])[..., 0]
    axes = poses[..., :3, :3].swapaxes(-1, -2)
    axes[...] = (rotation @ axes[..., None])[..., 0]
    poses[..., 3, :] = [0, 0, 0, 1]
    return np.ma.array(poses, mask=mask.copy() if mask.any() else np.ma.nomask)


def _round_covariances_to_float32(covariances):
    rounded = covariances.float()
    with torch.no_grad():
        wide = covariances.detach()
        stored = rounded.double()
        needs_correction = _shifted_covariance_is_positive(
            wide, _covariance_tolerance(wide)
        ) & ~_shifted_covariance_is_positive(stored, _covariance_tolerance(stored))
        # Bound the spectral effect of rounding by making the added diagonal
        # dominate the rounding error in each row.
        diagonal = rounded.diagonal(dim1=-2, dim2=-1)
        bound = diagonal.double() + (stored - wide).abs().sum(dim=-1)
        lifted = bound.float()
        lifted = torch.where(
            lifted.double() < bound,
            torch.nextafter(lifted, torch.full_like(lifted, torch.inf)),
            lifted,
        )
        correction = torch.where(needs_correction[..., None], lifted - diagonal, 0.0)
    return rounded + torch.diag_embed(correction)


class _PlanarChange:
    def __init__(self, origin, *, from_ego_pose=False):
        # The public anchor determines local precision. Its float64 working copy
        # also serves narrow anchors when composing the world registration.
        self.promote_numpy = is_tensor(origin) and not _is_float32_or_narrower(origin)
        if from_ego_pose:
            origin = planar_pose(world_geometry(origin))
        self.origin = world_geometry(planar_origin(origin))
        self.yaw = self.origin[2]
        ops = torch if is_tensor(self.origin) else np
        self.to_old = _planar_matrix(self.origin)
        # Left quaternion product by the yaw rotation from old axes to new.
        a, b = ops.cos(self.yaw / 2), ops.sin(self.yaw / 2)
        z = b * 0
        self.quaternion = _matrix((a, b, z, z), (-b, a, z, z), (z, z, a, -b), (z, z, b, a))

    def to_new(self):
        x, y = self.origin[:2]
        c, s = self.to_old[0, 0], self.to_old[1, 0]
        return _homogeneous(self.to_old[:3, :3].T, _stack(-c * x - s * y, s * x - c * y, c * 0))

    def local_pair(self, values, transform):
        return geometry_pair(
            geometry_array(values), transform, promote=self.promote_numpy and not is_tensor(values)
        )

    def xy(self, values, *, point=False):
        if values is None:
            return None
        values, rotation = self.local_pair(values, self.to_old[:2, :2].T)
        return _rotate_xy(values, rotation, self.origin[:2] if point else None)

    def poses(self, values):
        if values is None:
            return None
        values, rotation = self.local_pair(values, self.to_old[:3, :3].T)
        if np.ma.isMaskedArray(values) and not is_tensor(self.origin):
            # Goal and start poses are missing by row. Ego poses may instead
            # have missing components whose masks depend on the rotation.
            mask = np.ma.getmaskarray(values)
            if (mask == mask[..., :1, :1]).all():
                return _rotate_pose_rows(values, rotation, self.origin, mask)
        axes = rotate_components(values[..., :3, :3].swapaxes(-1, -2), rotation).swapaxes(-1, -2)
        if np.ma.isMaskedArray(axes):
            # The data contract represents an unknown rotation as one missing block.
            axes.mask[...] = axes.mask.any(axis=(-2, -1), keepdims=True)
        offset = _rotate_xy(values[..., :3, 3], rotation, self.origin[:2])
        bottom_mask = (
            np.ma.getmaskarray(values[..., 3:, :]) if np.ma.isMaskedArray(values) else None
        )
        return _homogeneous(axes, offset, bottom_mask=bottom_mask)

    def covariances(self, values):
        """``R C R^T`` for [..., 3, 3] covariances: rotate the columns, then the rows."""
        if values is None:
            return None
        values = geometry_array(values)
        wide, rotation = geometry_pair(world_geometry(values), self.to_old[:3, :3].T)
        columns = rotate_components(wide.swapaxes(-1, -2), rotation).swapaxes(-1, -2)
        moved = rotate_components(columns, rotation)
        symmetric = 0.5 * moved + 0.5 * moved.swapaxes(-1, -2)
        if is_tensor(values) and values.dtype == torch.float32:
            return _round_covariances_to_float32(symmetric).to(device=values.device)
        return symmetric

    def registration(self, values):
        if values is None:
            return None
        old, change = geometry_pair(world_geometry(values), self.to_old)
        rotation = old[:3, :3]
        axes = rigid_matmul(rotation, change[:3, :3])
        offset = rigid_matmul(rotation, change[:3, 3]) + old[:3, 3]
        return _homogeneous(axes, offset)

    def objects(self, group):
        headings = group.headings
        if headings is not None:
            headings, yaw = self.local_pair(headings, self.yaw)
            headings = (headings - yaw + np.pi) % (2 * np.pi) - np.pi
        orientations = group.orientations
        changes = dict(
            positions=self.xy(group.positions, point=True),
            headings=headings,
            velocities=self.xy(group.velocities),
            accelerations=self.xy(group.accelerations),
            orientations=None
            if orientations is None
            else rotate_components(*self.local_pair(orientations, self.quaternion)),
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
        change = _PlanarChange(ego.poses_3d[i], from_ego_pose=True)
    else:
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
            position_covariances_3d=change.covariances(ego.position_covariances_3d),
        )

    def transform_objects(objects):
        return replace(objects, **{k: change.objects(v) for k, v in objects.iter_groups()})

    annotations = scene.annotations
    if annotations is not None:
        annotations = replace(
            annotations,
            values=transform_objects(annotations.values),
            source_label_names=dict(annotations.source_label_names),
        )
    registration = change.registration(scene.global_origin_3d)
    if model_data:
        model_data = reanchor_model_data(model_data, change.to_new())
    return replace(
        scene,
        scene_metadata=replace(scene.scene_metadata),
        ego=ego,
        annotations=annotations,
        goal_poses_3d=change.poses(scene.goal_poses_3d),
        start_poses_3d=change.poses(scene.start_poses_3d),
        global_origin_3d=registration,
        model_data=model_data,
    )
