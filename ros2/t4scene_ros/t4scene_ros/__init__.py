"""Convert T4Scene observations and outputs to and from ROS 2 messages."""

from collections.abc import Sequence

import numpy as np
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory
from autoware_vehicle_msgs.msg import SteeringReport
from builtin_interfaces.msg import Time
from geometry_msgs.msg import AccelWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message, serialize_message
from t4scene import ControlOutput, PlanningOutput
from t4scene.data.array_ops import contains_tensor, to_numpy
from t4scene.data.ego import EgoStatus
from t4scene.data.timestamps import as_int64
from t4scene.protobuf import control_output_pb2, planning_output_pb2

from . import _native


def stamp(ns: int) -> Time:
    """Represent an integer decision time exactly on the ROS clock."""
    sec, nsec = _native.stamp(as_int64(ns, "stamp"))
    return Time(sec=sec, nanosec=nsec)


def _serialize(message, expected):
    if not isinstance(message, expected):
        raise TypeError(f"expected {expected.__name__}, got {type(message).__name__}")
    return serialize_message(message)


def _triple(values: Sequence[float]) -> tuple[float, float, float]:
    x, y, z = values
    if any(v is None or np.ma.is_masked(v) for v in (x, y, z)):
        raise ValueError("expected three known values")
    return float(x), float(y), float(z)


def _snapshot(ego: EgoStatus) -> EgoStatus:
    if contains_tensor(ego):
        ego = to_numpy(ego, detach=True, copy_arrays=False)
    ego.validate()
    return ego


def to_odometry(
    ego: EgoStatus,
    world_from_ego: Sequence[float] | None = None,
    *,
    scene_frame: str = "map",
    body_frame: str = "base_link",
) -> Odometry:
    """Write 3D pose and body twist, or project onto a supplied planar (x, y, yaw)."""
    anchor = None if world_from_ego is None else _triple(world_from_ego)
    data = _native.to_odometry(_snapshot(ego), anchor, scene_frame, body_frame)
    return deserialize_message(data, Odometry)


def from_odometry(
    message: Odometry, *, scene_frame: str = "map", body_frame: str = "base_link"
) -> EgoStatus:
    """Read pose, position covariance and Scene-axis velocities at the odometry time."""
    return EgoStatus(
        **_native.from_odometry(_serialize(message, Odometry), scene_frame, body_frame)
    )


def to_steering_report(ego: EgoStatus) -> SteeringReport:
    """Write the measured tire angle at its measurement time."""
    return deserialize_message(_native.to_steering_report(_snapshot(ego)), SteeringReport)


def from_steering_report(message: SteeringReport) -> EgoStatus:
    """Read the tire angle and its measurement time."""
    return EgoStatus(**_native.from_steering_report(_serialize(message, SteeringReport)))


def to_acceleration(
    ego: EgoStatus,
    *,
    planar: bool = False,
    in_body_frame: bool = True,
    scene_frame: str = "map",
    body_frame: str = "base_link",
) -> AccelWithCovarianceStamped:
    """Write linear acceleration. Body axes require an aligned ego pose."""
    data = _native.to_acceleration(_snapshot(ego), planar, in_body_frame, scene_frame, body_frame)
    return deserialize_message(data, AccelWithCovarianceStamped)


def from_acceleration(
    message: AccelWithCovarianceStamped,
    odometry: EgoStatus | None = None,
    *,
    scene_frame: str = "map",
    body_frame: str = "base_link",
) -> EgoStatus:
    """Read Scene-axis acceleration. Pass aligned odometry for body-axis messages."""
    data = _serialize(message, AccelWithCovarianceStamped)
    pose = None if odometry is None else _snapshot(odometry)
    return EgoStatus(**_native.from_acceleration(data, pose, scene_frame, body_frame))


def to_ego_feedback(
    ego: EgoStatus, world_from_ego: Sequence[float], timestamp_ns: int
) -> tuple[Odometry, SteeringReport, AccelWithCovarianceStamped]:
    """Project three aligned measurements for a planar trajectory follower."""
    odom, tire, accel = _native.to_ego_feedback(
        _snapshot(ego), _triple(world_from_ego), as_int64(timestamp_ns, "timestamp_ns")
    )
    return (
        deserialize_message(odom, Odometry),
        deserialize_message(tire, SteeringReport),
        deserialize_message(accel, AccelWithCovarianceStamped),
    )


def from_ego_feedback(
    odometry: Odometry, steering: SteeringReport, acceleration: AccelWithCovarianceStamped
) -> EgoStatus:
    """Combine simultaneous odometry, tire steering and linear acceleration."""
    fields = _native.from_ego_feedback(
        _serialize(odometry, Odometry),
        _serialize(steering, SteeringReport),
        _serialize(acceleration, AccelWithCovarianceStamped),
    )
    return EgoStatus(**fields)


def to_trajectory(
    plan: PlanningOutput,
    world_from_ego: Sequence[float],
    *,
    initial_motion: Sequence[float] | None = None,
) -> Trajectory:
    """Place one candidate in map axes at its reference time, optionally prepending its origin."""
    motion = None if initial_motion is None else _triple(initial_motion)
    data = _native.to_trajectory(
        plan.to_proto().SerializeToString(), _triple(world_from_ego), motion
    )
    return deserialize_message(data, Trajectory)


def from_trajectory(message: Trajectory, world_from_ego: Sequence[float]) -> PlanningOutput:
    """Read one uniformly sampled candidate relative to the supplied plan-time map pose."""
    data = _native.from_trajectory(_serialize(message, Trajectory), _triple(world_from_ego))
    return PlanningOutput.from_proto(planning_output_pb2.PlanningOutput.FromString(data))


def to_control(output: ControlOutput) -> Control:
    """Encode the command, preserving explicit zero and optional field presence."""
    data = _native.to_control(output.to_proto().SerializeToString())
    return deserialize_message(data, Control)


def from_control(message: Control) -> ControlOutput:
    """Read a command using the top-level decision stamp and ROS presence flags."""
    data = _native.from_control(_serialize(message, Control))
    return ControlOutput.from_proto(control_output_pb2.ControlOutput.FromString(data))
