"""Public ROS 2 conversions on a rotated, moving ego with a held reference."""

import math
from dataclasses import replace

import numpy as np
import pytest
from autoware_control_msgs.msg import Control
from t4scene import ControlOutput, PlanningOutput
from t4scene.data.ego import EgoStatus
from t4scene_ros import (
    from_acceleration,
    from_control,
    from_ego_feedback,
    from_odometry,
    from_steering_report,
    from_trajectory,
    stamp,
    to_acceleration,
    to_control,
    to_ego_feedback,
    to_odometry,
    to_steering_report,
    to_trajectory,
)


@pytest.mark.parametrize("optional", [None, 0.0, -0.25])
def test_command_presence_survives_roundtrip(optional):
    output = ControlOutput(-1, 0.125, -2.0, optional, optional, optional)
    message = to_control(output)
    assert (message.stamp.sec, message.stamp.nanosec) == (-1, 999999999)
    assert message.longitudinal.is_defined_acceleration == (optional is not None)
    message.lateral.stamp = stamp(27)
    message.longitudinal.stamp = stamp(42)
    assert from_control(message) == output
    message.longitudinal.acceleration = 5.0
    message.longitudinal.is_defined_acceleration = False
    assert from_control(message).acceleration_mps2 is None


@pytest.mark.parametrize("acceleration", [None, -0.3])
@pytest.mark.parametrize("rate", [None, 0.4])
@pytest.mark.parametrize("jerk", [None, -0.7])
def test_control_rounds_each_defined_target_to_ros_float32(acceleration, rate, jerk):
    output = ControlOutput(-1, 0.1, -2.2, acceleration, rate, jerk)
    message = to_control(output)
    lat, lon = message.lateral, message.longitudinal
    assert lat.stamp == lon.stamp == message.stamp == stamp(-1)
    assert lon.is_defined_acceleration == (acceleration is not None)
    assert lat.is_defined_steering_tire_rotation_rate == (rate is not None)
    assert lon.is_defined_jerk == (jerk is not None)
    assert lat.steering_tire_angle == float(np.float32(0.1))
    assert lon.velocity == float(np.float32(-2.2))
    assert lon.acceleration == float(np.float32(acceleration or 0.0))
    assert lat.steering_tire_rotation_rate == float(np.float32(rate or 0.0))
    assert lon.jerk == float(np.float32(jerk or 0.0))

    # A locally populated ROS message can still hold Python's full precision.
    lat.steering_tire_angle, lon.velocity = 0.1, -2.2
    lon.acceleration, lat.steering_tire_rotation_rate, lon.jerk = -0.3, 0.4, -0.7
    assert from_control(message) == ControlOutput(
        -1,
        float(np.float32(0.1)),
        float(np.float32(-2.2)),
        None if acceleration is None else float(np.float32(-0.3)),
        None if rate is None else float(np.float32(0.4)),
        None if jerk is None else float(np.float32(-0.7)),
    )


def test_invalid_time_and_narrowing_are_reported():
    with pytest.raises(ValueError, match="range"):
        stamp(2**31 * 1_000_000_000)
    with pytest.raises(ValueError, match="float32"):
        to_control(ControlOutput(0, 1e100, 1.0))
    with pytest.raises(TypeError, match="Control"):
        from_control(stamp(0))


@pytest.mark.parametrize("ns", [True, 1.5, -(2**31) * 10**9 - 1, 2**31 * 10**9])
def test_control_requires_an_integer_timestamp_in_ros_range(ns):
    with pytest.raises(ValueError):
        to_control(ControlOutput(ns, 0.0, 0.0))


def test_control_rejects_invalid_decision_stamp():
    message = Control()
    message.stamp.nanosec = 1_000_000_000
    with pytest.raises(ValueError):
        from_control(message)


@pytest.mark.parametrize(
    "output",
    [
        ControlOutput(0, math.nan, 1.0),
        ControlOutput(0, 0.1, math.inf),
        ControlOutput(0, 0.1, 1.0, acceleration_mps2=-1e100),
        ControlOutput(0, 0.1, 1.0, steering_tire_rotation_rate_radps=math.nan),
        ControlOutput(0, 0.1, 1.0, jerk_mps3=math.inf),
    ],
)
def test_control_rejects_invalid_targets(output):
    with pytest.raises(ValueError):
        to_control(output)


@pytest.mark.parametrize(
    "axis,field",
    [
        ("longitudinal", "acceleration"),
        ("lateral", "steering_tire_rotation_rate"),
        ("longitudinal", "jerk"),
    ],
)
def test_control_only_checks_defined_optional_payloads(axis, field):
    message = Control()
    command = getattr(message, axis)
    setattr(command, field, math.nan)
    assert from_control(message) == ControlOutput(0, 0.0, 0.0)
    setattr(command, f"is_defined_{field}", True)
    with pytest.raises(ValueError):
        from_control(message)


def test_individual_measurements_use_their_own_clocks_and_axes():
    ego = EgoStatus(
        ego_pose_3d=np.array(
            [
                [1.0, 0.0, 0.0, 2.0],
                [0.0, 0.0, -1.0, 3.0],
                [0.0, 1.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        ego_velocity_3d=np.array([1.0, 2.0, 3.0]),
        angular_velocity_3d=np.array([0.0, 0.5, 0.0]),
        position_covariance_3d=np.diag([0.1, 0.2, 0.3]),
        ego_acceleration_3d=np.array([1.0, -2.0, 3.0]),
        tire_steering_angle=0.125,
        odometry_timestamp_ns=-1,
        acceleration_timestamp_ns=-1,
        tire_steering_timestamp_ns=121,
    )
    frames = {"scene_frame": "world", "body_frame": "car"}
    odom = to_odometry(ego, **frames)
    assert odom.twist.twist.linear.z == pytest.approx(-2.0)
    assert odom.pose.pose.position.z == 4.0
    with pytest.raises(ValueError, match="frame"):
        from_odometry(odom)
    pose = from_odometry(odom, **frames)
    pose.validate()
    assert pose.ego_pose_3d == pytest.approx(ego.ego_pose_3d)
    assert pose.position_covariance_3d == pytest.approx(ego.position_covariance_3d)
    assert pose.ego_velocity_3d == pytest.approx(ego.ego_velocity_3d)
    assert pose.angular_velocity_3d == pytest.approx(ego.angular_velocity_3d)
    assert pose.odometry_timestamp_ns == -1
    assert pose.ego_acceleration_3d is pose.tire_steering_angle is None

    tire = from_steering_report(to_steering_report(ego))
    assert tire.tire_steering_angle == 0.125
    assert tire.tire_steering_timestamp_ns == 121
    assert tire.ego_pose_3d is None

    body = to_acceleration(ego, **frames)
    assert body.header.frame_id == "car"
    assert body.accel.accel.linear.z == pytest.approx(2.0)
    with pytest.raises(ValueError, match="aligned"):
        from_acceleration(body, **frames)
    with pytest.raises(ValueError, match="aligned"):
        from_acceleration(body, replace(pose, odometry_timestamp_ns=0), **frames)
    accel = from_acceleration(body, pose, **frames)
    assert accel.ego_pose_3d is None
    assert accel.ego_acceleration_3d == pytest.approx(ego.ego_acceleration_3d)
    world = to_acceleration(accel, in_body_frame=False, **frames)
    assert world.header.frame_id == "world"
    assert from_acceleration(world, **frames).ego_acceleration_3d == pytest.approx(
        ego.ego_acceleration_3d
    )


@pytest.mark.parametrize("scene,body", [("/car", "car"), ("/", "car"), ("map", "")])
def test_ambiguous_or_empty_frame_names_are_rejected(scene, body):
    ego = EgoStatus(ego_acceleration_3d=np.array([1.0, 0.0, 0.0]), acceleration_timestamp_ns=42)
    frames = {"scene_frame": scene, "body_frame": body}
    msg = to_acceleration(ego, in_body_frame=False)
    msg.header.frame_id = scene
    with pytest.raises(ValueError, match="distinct"):
        from_acceleration(msg, **frames)
    with pytest.raises(ValueError, match="distinct"):
        to_acceleration(ego, in_body_frame=False, **frames)


def test_motion_and_anchor_follow_the_plan_clock():
    plan = PlanningOutput(
        timestamp_ns=100_000_000,
        interval_ns=600_000_000,
        poses=np.array([[[2.0, 0.0, 0.0], [2.0, 1.0, -math.pi / 2]]]),
        longitudinal_velocity_mps=np.array([[-2.0, 0.0]]),
        acceleration_mps2=np.array([[1.0, 2.0]]),
        front_wheel_angle_rad=np.array([[0.125, 0.0]]),
    )
    origin = (4.0, 10.0, math.pi / 2)
    msg = to_trajectory(plan, origin, initial_motion=(-1.0, -0.5, 0.25))
    assert msg.header.stamp == stamp(100_000_000)
    start, first, second = msg.points
    assert start.pose.position.x == 4.0 and start.longitudinal_velocity_mps == -1.0
    assert start.acceleration_mps2 == 0.5
    assert first.pose.position.y == 12.0 and first.front_wheel_angle_rad == 0.125
    assert first.longitudinal_velocity_mps == -2.0
    assert first.acceleration_mps2 == -1.0
    assert second.pose.position.x == pytest.approx(3.0)
    assert second.pose.orientation.w == 1.0 and second.acceleration_mps2 == 2.0
    assert (second.time_from_start.sec, second.time_from_start.nanosec) == (1, 200_000_000)
    assert len(to_trajectory(plan, origin).points) == 2
    for message in (msg, to_trajectory(plan, origin)):
        restored = from_trajectory(message, origin)
        assert restored.timestamp_ns == plan.timestamp_ns
        assert restored.interval_ns == plan.interval_ns
        assert restored.poses == pytest.approx(plan.poses)
        assert restored.longitudinal_velocity_mps == pytest.approx(plan.longitudinal_velocity_mps)
        assert restored.acceleration_mps2 == pytest.approx(plan.acceleration_mps2)
        assert restored.front_wheel_angle_rad == pytest.approx(plan.front_wheel_angle_rad)
    with pytest.raises(ValueError, match="time-zero"):
        from_trajectory(msg, (0, 0, 0))
    second.time_from_start.nanosec += 1
    with pytest.raises(ValueError, match="uniform"):
        from_trajectory(msg, origin)
    with pytest.raises(ValueError, match="supply speed"):
        to_trajectory(replace(plan, acceleration_mps2=None), origin)


def test_small_plan_offsets_survive_a_projected_map_origin():
    plan = PlanningOutput(
        timestamp_ns=0,
        interval_ns=100_000_000,
        poses=np.array([[[0.1, -0.05, 0.0]]], dtype=np.float32),
        longitudinal_velocity_mps=np.ones((1, 1)),
        acceleration_mps2=np.zeros((1, 1)),
        front_wheel_angle_rad=np.zeros((1, 1)),
    )
    point = to_trajectory(plan, (4_000_000.0, 5_000_000.0, math.pi / 2)).points[0]
    assert point.pose.position.x == pytest.approx(4_000_000.05, abs=1e-7)
    assert point.pose.position.y == pytest.approx(5_000_000.1, abs=1e-7)


def test_measured_steering_and_body_axes():
    ego = EgoStatus.from_planar(
        ego_pose=np.array([1.0, 1.0, math.pi / 2]),
        ego_velocity=np.array([-1.0, 2.0]),
        ego_acceleration=np.array([0.0, 3.0]),
        angular_velocity_3d=np.array([0.0, 0.0, 0.5]),
        tire_steering_angle=0.125,
        steering_wheel_angle=0.7,
        acceleration_timestamp_ns=120,
        odometry_timestamp_ns=120,
        tire_steering_timestamp_ns=120,
    )
    odom, measured, accel = to_ego_feedback(ego, (3.0, 4.0, math.pi), 120)
    assert odom.header.stamp == accel.header.stamp == measured.stamp == stamp(120)
    assert odom.pose.pose.position.x == 3.0
    assert odom.twist.twist.linear.x == pytest.approx(2.0)
    assert odom.twist.twist.linear.y == pytest.approx(1.0)
    assert odom.twist.twist.angular.z == 0.5
    assert accel.accel.accel.linear.x == pytest.approx(3.0)
    assert measured.steering_tire_angle == 0.125
    restored = from_ego_feedback(odom, measured, accel)
    assert restored.ego_pose == pytest.approx([3.0, 4.0, math.pi])
    assert restored.ego_velocity == pytest.approx([-2.0, -1.0])
    assert restored.ego_acceleration == pytest.approx([-3.0, 0.0])
    assert restored.tire_steering_angle == 0.125
    measured.stamp = stamp(100)
    with pytest.raises(ValueError, match="aligned"):
        from_ego_feedback(odom, measured, accel)
    with pytest.raises(ValueError, match="masked"):
        to_odometry(ego)
    with pytest.raises(ValueError, match="masked"):
        to_acceleration(ego)
    with pytest.raises(ValueError, match="aligned"):
        to_ego_feedback(replace(ego, acceleration_timestamp_ns=100), (3.0, 4.0, 0.0), 120)
    with pytest.raises(ValueError, match="aligned"):
        to_ego_feedback(ego, (3.0, 4.0, 0.0), 150)
    with pytest.raises(ValueError, match="aligned"):
        to_ego_feedback(replace(ego, tire_steering_timestamp_ns=None), (3.0, 4.0, 0.0), 120)
    with pytest.raises(ValueError, match="rigid transform"):
        to_ego_feedback(
            replace(ego, ego_pose_3d=np.diag([2.0, 1.0, 1.0, 1.0])), (3.0, 4.0, 0.0), 120
        )
