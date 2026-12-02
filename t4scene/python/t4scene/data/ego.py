"""Vehicle dimensions and ego observations, at one time or over a sequence."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    import torch
else:
    from .array_ops import torch

from .array_ops import (
    Array,
    array_mask,
    geometry_array,
    geometry_pair,
    is_tensor,
    optional_row,
    rigid_rotation_for_validation,
    rotate_components,
    stack_optional,
    to_numpy,
    validate_shape,
    validate_snapshot,
    world_geometry,
)
from .timestamps import validate_timestamp


class TurnIndicator(IntEnum):
    UNKNOWN = 0
    DISABLED = 1
    LEFT = 2
    RIGHT = 3
    HAZARD = 4


@dataclass(slots=True)
class EgoShape:
    """Available vehicle dimensions in metres; offsets refer to base_link."""

    length: float | None = None  # Body length, m.
    width: float | None = None  # Body width, m.
    wheel_base: float | None = None  # Front-to-rear axle distance, m.
    base_link_to_front: float | None = (
        None  # Longitudinal distance from base_link to front bumper, m.
    )
    base_link_to_rear_axle: float | None = (
        None  # Signed offset, m; positive when base_link is ahead of rear axle.
    )

    @property
    def half_length(self) -> float | None:
        return None if self.length is None else self.length / 2

    @property
    def half_width(self) -> float | None:
        return None if self.width is None else self.width / 2

    @property
    def rear_axle_to_center(self) -> float | None:
        if (
            self.length is None
            or self.base_link_to_front is None
            or self.base_link_to_rear_axle is None
        ):
            return None
        return self.base_link_to_front - self.length / 2 + self.base_link_to_rear_axle


@dataclass(slots=True)
class EgoStatus:
    """Ego observations stored once in Scene coordinates.

    The *_3d fields are authoritative. Planar and longitudinal properties are
    derived, read-only views. Masks represent unknown components. Pose translation
    may be partial; its rotation must be fully known or fully masked. Sources that
    only supply heading must explicitly choose a planar orientation assumption.
    """

    ego_pose_3d: Array | None = None  # [4,4], vehicle-to-Scene transform; translation in m.
    ego_velocity_3d: Array | None = None  # [3], Scene vx/vy/vz, m/s.
    ego_acceleration_3d: Array | None = None  # [3], Scene ax/ay/az, m/s².
    angular_velocity_3d: Array | None = None  # [3], Scene angular velocity, rad/s.
    tire_steering_angle: float | None = None  # road-wheel angle, rad.
    steering_wheel_angle: float | None = None  # steering-wheel angle, rad.
    turn_indicator: TurnIndicator | None = None  # public indicator value.
    odometry_timestamp_ns: int | None = None  # measurement/alignment reference time, ns.
    acceleration_timestamp_ns: int | None = None  # measurement/alignment reference time, ns.
    tire_steering_timestamp_ns: int | None = None  # measurement/alignment reference time, ns.
    steering_wheel_timestamp_ns: int | None = None  # measurement/alignment reference time, ns.
    turn_indicator_timestamp_ns: int | None = None  # measurement/alignment reference time, ns.
    ego_shape: EgoShape | None = None
    position_covariance_3d: Array | None = (
        None  # [3,3], covariance of the ego position in Scene axes, m².
    )

    @classmethod
    def from_planar(
        cls, ego_pose=None, ego_velocity=None, ego_acceleration=None, ego_shape=None, **kwargs
    ):
        """Construct a planar observation explicitly assuming zero roll/pitch.

        Unknown height and vertical motion stay masked. Use the normal constructor
        for measured 3D data. This helper accepts no independent forward speed:
        longitudinal values are always derived from the canonical velocity.
        """
        return cls(
            ego_pose_3d=planar_pose_3d(ego_pose),
            ego_velocity_3d=planar_vector_3d(ego_velocity),
            ego_acceleration_3d=planar_vector_3d(ego_acceleration),
            ego_shape=ego_shape,
            **kwargs,
        )

    @property
    def ego_pose(self) -> Array | None:
        return planar_pose(self.ego_pose_3d)

    @property
    def ego_velocity(self) -> Array | None:
        return _planar_vector(self.ego_velocity_3d)

    @property
    def ego_acceleration(self) -> Array | None:
        return _planar_vector(self.ego_acceleration_3d)

    @property
    def longitudinal_speed(self) -> float | None:
        return optional_row(rotate_vector(self.ego_velocity_3d, self.ego_pose_3d, inverse=True), 0)

    @property
    def longitudinal_acceleration(self) -> float | None:
        # Independent acceleration must first be aligned to the pose reference time.
        if (
            self.acceleration_timestamp_ns is None
            or self.odometry_timestamp_ns is None
            or array_mask(self.acceleration_timestamp_ns).any()
            or array_mask(self.odometry_timestamp_ns).any()
            or self.acceleration_timestamp_ns != self.odometry_timestamp_ns
        ):
            return None
        return optional_row(
            rotate_vector(self.ego_acceleration_3d, self.ego_pose_3d, inverse=True), 0
        )

    @property
    def angular_velocity(self) -> Array | None:
        """Angular velocity in vehicle axes, derived from the Scene-axis vector."""
        return rotate_vector(self.angular_velocity_3d, self.ego_pose_3d, inverse=True)

    @property
    def yaw_rate(self) -> float | None:
        """Vehicle +z angular velocity, not the Euler heading derivative."""
        return optional_row(self.angular_velocity, 2)

    @validate_snapshot
    def validate(self) -> None:
        EgoSequence.from_statuses([self]).validate(1)


@dataclass(slots=True)
class EgoSequence:
    """Time columns of canonical Scene-axis ego observations and derived views."""

    poses_3d: Array | None = None  # [T,4,4], vehicle-to-Scene transform; translation in m.
    velocities_3d: Array | None = None  # [T,3], Scene vx/vy/vz, m/s.
    accelerations_3d: Array | None = None  # [T,3], Scene ax/ay/az, m/s².
    angular_velocities_3d: Array | None = None  # [T,3], Scene angular velocity, rad/s.
    tire_steering_angles: Array | None = None  # [T], road-wheel angle, rad.
    steering_wheel_angles: Array | None = None  # [T], steering-wheel angle, rad.
    turn_indicators: Array | None = None  # [T], public indicator value.
    odometry_timestamps_ns: Array | None = None  # [T], measurement/alignment reference time, ns.
    acceleration_timestamps_ns: Array | None = (
        None  # [T], measurement/alignment reference time, ns.
    )
    tire_steering_timestamps_ns: Array | None = (
        None  # [T], measurement/alignment reference time, ns.
    )
    steering_wheel_timestamps_ns: Array | None = (
        None  # [T], measurement/alignment reference time, ns.
    )
    turn_indicator_timestamps_ns: Array | None = (
        None  # [T], measurement/alignment reference time, ns.
    )
    shape: EgoShape | None = None
    available: Array | None = None  # bool [T], whether each observation is present.
    position_covariances_3d: Array | None = (
        None  # [T,3,3], covariance of the ego position in Scene axes, m².
    )

    @classmethod
    def from_planar(cls, poses=None, velocities=None, accelerations=None, shape=None, **kwargs):
        """Lift planar data with zero roll/pitch; leave z observations unknown."""
        return cls(
            poses_3d=planar_pose_3d(poses),
            velocities_3d=planar_vector_3d(velocities),
            accelerations_3d=planar_vector_3d(accelerations),
            shape=shape,
            **kwargs,
        )

    @property
    def poses(self) -> Array | None:
        return planar_pose(self.poses_3d)

    @property
    def velocities(self) -> Array | None:
        return _planar_vector(self.velocities_3d)

    @property
    def accelerations(self) -> Array | None:
        return _planar_vector(self.accelerations_3d)

    @property
    def longitudinal_speeds(self) -> Array | None:
        value = rotate_vector(self.velocities_3d, self.poses_3d, inverse=True)
        return None if value is None else value[..., 0]

    @property
    def longitudinal_accelerations(self) -> Array | None:
        value = rotate_vector(self.accelerations_3d, self.poses_3d, inverse=True)
        if value is None:
            return None
        a, b = self.acceleration_timestamps_ns, self.odometry_timestamps_ns
        # Masked observations can remain NumPy while their clocks move to Torch.
        a = None if a is None else to_numpy(a, copy_arrays=False)
        b = None if b is None else to_numpy(b, copy_arrays=False)
        if is_tensor(value):
            aligned = (
                a is not None
                and b is not None
                and not array_mask(a).any()
                and not array_mask(b).any()
                and np.array_equal(a, b)
            )
            if aligned:
                return value[..., 0]
            if value.requires_grad:
                raise ValueError("tensor acceleration projection requires aligned timestamps")
            value = to_numpy(value, copy_arrays=False)
        result = value[..., 0].copy()
        if a is None or b is None:
            return np.ma.masked_all(result.shape)
        mismatch = np.ma.filled(a != b, True) | array_mask(a) | array_mask(b)
        return np.ma.array(result, mask=np.ma.getmaskarray(result) | mismatch)

    @property
    def angular_velocities(self) -> Array | None:
        """Angular velocities in vehicle axes for each observation."""
        return rotate_vector(self.angular_velocities_3d, self.poses_3d, inverse=True)

    @property
    def yaw_rates(self) -> Array | None:
        value = self.angular_velocities
        return None if value is None else value[..., 2]

    def at(self, index: int) -> EgoStatus | None:
        if self.available is not None and not self.available[index]:
            return None
        return EgoStatus(
            ego_shape=self.shape,
            **{one: optional_row(getattr(self, many), index) for one, many, tail in _COLUMNS},
        )

    @classmethod
    def from_statuses(cls, statuses: Sequence[EgoStatus | None]) -> EgoSequence:
        shapes = [s.ego_shape for s in statuses if s is not None and s.ego_shape is not None]
        if shapes and any(shape != shapes[0] for shape in shapes):
            raise ValueError("a Scene must describe one ego vehicle")
        return cls(
            shape=shapes[0] if shapes else None,
            available=np.array([s is not None for s in statuses], dtype=bool),
            **{
                many: stack_optional(
                    [getattr(s, one) if s is not None else None for s in statuses], tail
                )
                for one, many, tail in _COLUMNS
            },
        )

    @validate_snapshot
    def validate(self, count: int) -> None:
        validate_shape(self.available, (count,), "ego availability")
        if self.available is not None and (
            np.asarray(self.available).dtype.kind != "b" or array_mask(self.available).any()
        ):
            raise ValueError("ego availability must be fully known booleans")
        for _one, many, tail in _COLUMNS:
            value = getattr(self, many)
            validate_shape(value, (count, *tail), many)
            if many.endswith("timestamps_ns"):
                validate_timestamp(value, (count,), many)
        selected = slice(None) if self.available is None else self.available
        if self.poses_3d is not None:
            _validate_poses(self.poses_3d[selected])
        if self.position_covariances_3d is not None:
            _validate_covariances(self.position_covariances_3d[selected])
        if self.turn_indicators is not None:
            turns = np.ma.asarray(self.turn_indicators[selected]).compressed()
            if not np.isin(turns, list(TurnIndicator)).all():
                raise ValueError("turn_indicator must be a public TurnIndicator value")


_COLUMNS = (
    ("ego_pose_3d", "poses_3d", (4, 4)),
    ("ego_velocity_3d", "velocities_3d", (3,)),
    ("ego_acceleration_3d", "accelerations_3d", (3,)),
    ("angular_velocity_3d", "angular_velocities_3d", (3,)),
    ("position_covariance_3d", "position_covariances_3d", (3, 3)),
    ("tire_steering_angle", "tire_steering_angles", ()),
    ("steering_wheel_angle", "steering_wheel_angles", ()),
    ("turn_indicator", "turn_indicators", ()),
    ("odometry_timestamp_ns", "odometry_timestamps_ns", ()),
    ("acceleration_timestamp_ns", "acceleration_timestamps_ns", ()),
    ("tire_steering_timestamp_ns", "tire_steering_timestamps_ns", ()),
    ("steering_wheel_timestamp_ns", "steering_wheel_timestamps_ns", ()),
    ("turn_indicator_timestamp_ns", "turn_indicator_timestamps_ns", ()),
)


def planar_vector_3d(value):
    """Lift Scene x/y observations without inventing a vertical measurement."""
    if value is None:
        return None
    if is_tensor(value):
        raise ValueError(
            "planar lifting requires NumPy component masks; construct explicit 3D tensors"
        )
    value = np.asanyarray(value)
    if value.shape[-1:] != (2,):
        raise ValueError("planar vectors require two components (x, y)")
    result = np.ma.masked_all((*value.shape[:-1], 3), dtype=value.dtype)
    result[..., :2] = value
    return result


def planar_pose_3d(value):
    """Explicit planar orientation (zero roll/pitch); height remains unknown."""
    if value is None:
        return None
    if is_tensor(value):
        raise ValueError(
            "planar lifting requires NumPy component masks; construct explicit 3D tensors"
        )
    value = np.ma.asarray(value)
    if value.shape[-1:] != (3,):
        raise ValueError("planar poses require three components (x, y, yaw)")
    if value.dtype.kind in "iu" and any(int(x) != float(x) for x in value.compressed()):
        raise ValueError("planar coordinates cannot be converted to float64 without loss")
    result = np.ma.array(np.broadcast_to(np.eye(4), (*value.shape[:-1], 4, 4)).copy(), mask=False)
    yaw = world_geometry(value[..., 2])
    c, s = np.ma.cos(yaw), np.ma.sin(yaw)
    result[..., 0, 0], result[..., 1, 1] = c, c
    result[..., 1, 0], result[..., 0, 1] = s, -s
    mask = np.ma.getmaskarray(result)
    mask[..., :3, :3] |= np.ma.getmaskarray(value)[..., 2, None, None]
    result.mask = mask
    result[..., :2, 3] = value[..., :2]
    result[..., 2, 3] = np.ma.masked
    return result


def planar_pose(value):
    """Project a rigid transform to (x, y, yaw in radians)."""
    if value is None:
        return None
    value = geometry_array(value)
    if is_tensor(value):
        return torch.stack(
            (value[..., 0, 3], value[..., 1, 3], torch.atan2(value[..., 1, 0], value[..., 0, 0])),
            dim=-1,
        )
    value = np.ma.asarray(value)
    result = np.ma.stack(
        (value[..., 0, 3], value[..., 1, 3], np.ma.arctan2(value[..., 1, 0], value[..., 0, 0])),
        axis=-1,
    )

    return result if np.ma.getmaskarray(result).any() else np.asarray(result)


def rotate_vector(vector, pose, *, inverse=False):
    """Rotate a possibly partial vector, masking only dependent components.

    Translation is irrelevant. A missing rotation makes all output axes unknown.
    Numerically zero coefficients do not require an unobserved input component.
    """
    if vector is None or pose is None:
        return None
    vector, rotation = geometry_pair(
        geometry_array(vector), geometry_array(pose[..., :3, :3]), promote=True
    )
    if inverse:
        rotation = rotation.swapaxes(-2, -1)
    return rotate_components(vector if is_tensor(vector) else np.ma.asarray(vector), rotation)


def _validate_poses(value):
    values = np.ma.asarray(value)
    if not np.isfinite(values.compressed()).all():
        raise ValueError("ego_pose_3d must contain finite rigid transforms")
    masks = np.ma.getmaskarray(values)
    rotations = values[..., :3, :3]
    partial = masks[..., :3, :3].any(axis=(-2, -1)) & ~masks[..., :3, :3].all(axis=(-2, -1))
    if partial.any():
        raise ValueError("ego_pose_3d rotation must be fully known or fully masked")
    known = ~masks[..., :3, :3].any(axis=(-2, -1))
    r = rigid_rotation_for_validation(rotations.data[known], "ego_pose_3d")
    if not (
        np.allclose(np.swapaxes(r, -1, -2) @ r, np.eye(3), atol=1e-6)
        and np.allclose(np.linalg.det(r), 1.0, atol=1e-6)
    ):
        raise ValueError("ego_pose_3d must be a rigid transform")
    bottom = values[..., 3, :]
    if np.any(np.ma.filled(bottom != np.array([0, 0, 0, 1]), False)):
        raise ValueError("ego_pose_3d must have rigid homogeneous bottom row")


def covariance_faults(covariances):
    """Why each ``[..., 3, 3]`` position covariance is unusable: ``(asymmetric, indefinite)``.

    The one rule of both SDKs and the ROS2 generator, for finite matrices. With
    ``tau = 1e-6 * (1 + |trace C|)``, ``C`` is symmetric when the differences of its
    three pairs of mirrored entries have a Euclidean norm of at most ``tau``, and
    positive semidefinite when its symmetric part plus ``tau I`` has a Cholesky factor:
    every eigenvalue is then above ``-tau``. Neither answer depends on the Scene axes,
    and a weighted mean of two valid covariances is valid. ``tau`` is the tolerance of
    the pose checks: wide enough for a covariance kept and rotated in float32.
    """
    c = np.asarray(covariances, dtype=np.float64).reshape(-1, 9).T
    tau = 1e-6 * (1.0 + np.abs(c[0] + c[4] + c[8]))
    asymmetric = np.sqrt((c[1] - c[3]) ** 2 + (c[2] - c[6]) ** 2 + (c[5] - c[7]) ** 2) > tau
    xy, xz, yz = 0.5 * (c[1] + c[3]), 0.5 * (c[2] + c[6]), 0.5 * (c[5] + c[7])
    with np.errstate(divide="ignore", invalid="ignore"):
        d0 = c[0] + tau
        l10, l20 = xy / d0, xz / d0
        d1 = c[4] + tau - l10 * xy
        l21 = (yz - l20 * xy) / d1
        d2 = c[8] + tau - l20 * xz - l21 * l21 * d1
    return asymmetric, ~((d0 > 0) & (d1 > 0) & (d2 > 0))


def _validate_covariances(value):
    values = np.ma.asarray(value)
    masks = np.ma.getmaskarray(values).reshape(len(values), 9)
    if (masks.any(axis=1) & ~masks.all(axis=1)).any():
        raise ValueError("position_covariance_3d must be fully known or fully masked")
    known = np.asarray(values.data, dtype=np.float64).reshape(len(values), 9)[~masks.any(axis=1)]
    if not np.isfinite(known).all():
        raise ValueError("position_covariance_3d must be finite")
    asymmetric, indefinite = covariance_faults(known)
    if asymmetric.any():
        raise ValueError("position_covariance_3d must be symmetric")
    if indefinite.any():
        raise ValueError("position_covariance_3d must be positive semidefinite")


def _planar_vector(value):
    if value is None:
        return None
    result = value[..., :2]
    if is_tensor(result):
        return result
    return result if np.ma.getmaskarray(result).any() else np.asarray(result)
