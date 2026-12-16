"""Planar ROS 2 conversions for T4Scene snapshots, without a running ROS context."""

from math import cos, isfinite, sin

import numpy as np
from autoware_control_msgs.msg import Control
from autoware_planning_msgs.msg import Trajectory, TrajectoryPoint
from autoware_vehicle_msgs.msg import SteeringReport
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import AccelWithCovarianceStamped, Pose
from nav_msgs.msg import Odometry
from t4scene import ControlOutput, PlanningOutput
from t4scene.data.ego import EgoStatus, rotate_vector
from t4scene.data.timestamps import as_int64

_NS = 1_000_000_000


def stamp(ns: int) -> Time:
    """Represent an integer decision time exactly on the ROS clock."""
    sec, nsec = divmod(int(as_int64(ns, "stamp")), _NS)
    if not -(2**31) <= sec < 2**31:
        raise ValueError("timestamp outside ROS Time range")
    return Time(sec=sec, nanosec=nsec)


def _known(value, field):
    if value is None or np.ma.is_masked(value) or not isfinite(value):
        raise ValueError(f"missing or non-finite {field}")
    return float(value)


def _pose(x, y, yaw):
    pose = Pose()
    pose.position.x = _known(x, "x")
    pose.position.y = _known(y, "y")
    angle = _known(yaw, "yaw") / 2
    pose.orientation.z = sin(angle)
    pose.orientation.w = cos(angle)
    return pose


def feedback(
    ego: EgoStatus, world_from_ego, timestamp_ns: int
) -> tuple[Odometry, SteeringReport, AccelWithCovarianceStamped]:
    """Convert aligned feedback at the supplied decision time and map pose (x, y, yaw)."""
    time = stamp(timestamp_ns)
    for measurement in (
        ego.odometry_timestamp_ns,
        ego.acceleration_timestamp_ns,
        ego.tire_steering_timestamp_ns,
    ):
        if measurement is None or np.ma.is_masked(measurement) or measurement != timestamp_ns:
            raise ValueError(
                "odometry, acceleration and tire steering must be aligned to the decision time"
            )
    ego.validate()
    odom = Odometry(child_frame_id="base_link")
    odom.header.stamp = time
    odom.header.frame_id = "map"
    odom.pose.pose = _pose(*world_from_ego)
    odom.twist.twist.angular.z = _known(ego.yaw_rate, "yaw rate")
    steering = SteeringReport(
        stamp=time, steering_tire_angle=_known(ego.tire_steering_angle, "tire steering angle")
    )
    accel = AccelWithCovarianceStamped()
    accel.header.frame_id = "base_link"
    accel.header.stamp = time
    for source, target, name in (
        (ego.ego_velocity_3d, odom.twist.twist.linear, "speed"),
        (ego.ego_acceleration_3d, accel.accel.accel.linear, "acceleration"),
    ):
        local = rotate_vector(source, ego.ego_pose_3d, inverse=True)
        if local is None:
            raise ValueError(f"missing {name} or ego pose")
        target.x = _known(local[0], f"longitudinal {name}")
        target.y = _known(local[1], f"lateral {name}")
    return odom, steering, accel


def trajectory(plan: PlanningOutput, world_from_ego, *, initial_motion=None) -> Trajectory:
    """Place a selected, fully populated plan in map axes, optionally prepending its origin."""
    plan.validate()
    fields = (plan.longitudinal_velocity_mps, plan.acceleration_mps2, plan.front_wheel_angle_rad)
    if len(plan.poses) != 1 or any(field is None for field in fields):
        raise ValueError(
            "select one trajectory and supply speed, acceleration and front wheel angle"
        )
    x, y, yaw = (_known(v, "plan anchor") for v in world_from_ego)
    c, s = cos(yaw), sin(yaw)
    msg = Trajectory()
    msg.header.frame_id = "map"
    msg.header.stamp = stamp(plan.timestamp_ns)

    def append(ns, pose, velocity, acceleration, wheel):
        sec, nsec = divmod(int(ns), _NS)
        if sec >= 2**31:
            raise ValueError("trajectory time outside ROS Duration range")
        msg.points.append(
            TrajectoryPoint(
                pose=pose,
                time_from_start=Duration(sec=sec, nanosec=nsec),
                longitudinal_velocity_mps=_known(velocity, "speed"),
                acceleration_mps2=_known(acceleration, "acceleration"),
                front_wheel_angle_rad=_known(wheel, "front wheel angle"),
            )
        )

    if initial_motion is not None:
        append(0, _pose(x, y, yaw), *initial_motion)
    # Preserve small local offsets when adding a projected map origin.
    for i, (dx, dy, heading) in enumerate(np.asarray(plan.poses[0], dtype=np.float64)):
        pose = _pose(x + c * dx - s * dy, y + s * dx + c * dy, yaw + heading)
        append((i + 1) * int(plan.interval_ns), pose, *(field[0, i] for field in fields))
    return msg


def to_control(output: ControlOutput) -> Control:
    """Encode the command, preserving explicit zero and optional field presence."""
    output.validate()
    message = Control(stamp=stamp(output.timestamp_ns))
    lat, lon = message.lateral, message.longitudinal
    lat.stamp = lon.stamp = message.stamp
    lat.steering_tire_angle = float(output.steering_tire_angle_rad)
    lon.velocity = float(output.velocity_mps)
    if output.acceleration_mps2 is not None:
        lon.acceleration = float(output.acceleration_mps2)
        lon.is_defined_acceleration = True
    if output.steering_tire_rotation_rate_radps is not None:
        lat.steering_tire_rotation_rate = float(output.steering_tire_rotation_rate_radps)
        lat.is_defined_steering_tire_rotation_rate = True
    if output.jerk_mps3 is not None:
        lon.jerk = float(output.jerk_mps3)
        lon.is_defined_jerk = True
    return message


def from_control(message: Control) -> ControlOutput:
    """Decode a command using its top-level decision stamp and ROS presence flags."""
    lat, lon = message.lateral, message.longitudinal
    output = ControlOutput(
        timestamp_ns=message.stamp.sec * _NS + message.stamp.nanosec,
        steering_tire_angle_rad=lat.steering_tire_angle,
        velocity_mps=lon.velocity,
        acceleration_mps2=lon.acceleration if lon.is_defined_acceleration else None,
        steering_tire_rotation_rate_radps=lat.steering_tire_rotation_rate
        if lat.is_defined_steering_tire_rotation_rate
        else None,
        jerk_mps3=lon.jerk if lon.is_defined_jerk else None,
    )
    output.validate()
    return output
