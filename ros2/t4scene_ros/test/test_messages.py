"""Public ROS 2 conversions on a rotated, moving ego with a held reference."""

import math
from dataclasses import replace

import numpy as np
import pytest
from t4scene import ControlOutput, PlanningOutput
from t4scene.data.ego import EgoStatus
from t4scene_ros import feedback, from_control, stamp, to_control, trajectory


@pytest.mark.parametrize("optional", [None, 0.0, -0.25])
def test_command_presence_survives_roundtrip(optional):
    output = ControlOutput(-1, 0.125, -2.0, optional, optional, optional)
    message = to_control(output)
    assert (message.stamp.sec, message.stamp.nanosec) == (-1, 999999999)
    assert message.longitudinal.is_defined_acceleration == (optional is not None)
    assert from_control(message) == output
    message.longitudinal.acceleration = 5.0
    message.longitudinal.is_defined_acceleration = False
    assert from_control(message).acceleration_mps2 is None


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
    msg = trajectory(plan, origin, initial_motion=(-1.0, -0.5, 0.25))
    assert msg.header.stamp == stamp(100_000_000)
    start, first, second = msg.points
    assert start.pose.position.x == 4.0 and start.longitudinal_velocity_mps == -1.0
    assert first.pose.position.y == 12.0 and first.front_wheel_angle_rad == 0.125
    assert first.longitudinal_velocity_mps == -2.0
    assert second.pose.position.x == pytest.approx(3.0)
    assert second.pose.orientation.w == 1.0 and second.acceleration_mps2 == 2.0
    assert (second.time_from_start.sec, second.time_from_start.nanosec) == (1, 200_000_000)
    assert len(trajectory(plan, origin).points) == 2
    with pytest.raises(ValueError, match="supply speed"):
        trajectory(replace(plan, acceleration_mps2=None), origin)


def test_small_plan_offsets_survive_a_projected_map_origin():
    plan = PlanningOutput(
        timestamp_ns=0,
        interval_ns=100_000_000,
        poses=np.array([[[0.1, -0.05, 0.0]]], dtype=np.float32),
        longitudinal_velocity_mps=np.ones((1, 1)),
        acceleration_mps2=np.zeros((1, 1)),
        front_wheel_angle_rad=np.zeros((1, 1)),
    )
    point = trajectory(plan, (4_000_000.0, 5_000_000.0, math.pi / 2)).points[0]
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
    odom, measured, accel = feedback(ego, (3.0, 4.0, math.pi), 120)
    assert odom.header.stamp == accel.header.stamp == measured.stamp == stamp(120)
    assert odom.pose.pose.position.x == 3.0
    assert odom.twist.twist.linear.x == pytest.approx(2.0)
    assert odom.twist.twist.linear.y == pytest.approx(1.0)
    assert odom.twist.twist.angular.z == 0.5
    assert accel.accel.accel.linear.x == pytest.approx(3.0)
    assert measured.steering_tire_angle == 0.125
    with pytest.raises(ValueError, match="aligned"):
        feedback(replace(ego, acceleration_timestamp_ns=100), (3.0, 4.0, 0.0), 120)
    with pytest.raises(ValueError, match="aligned"):
        feedback(ego, (3.0, 4.0, 0.0), 150)
    with pytest.raises(ValueError, match="aligned"):
        feedback(replace(ego, tire_steering_timestamp_ns=None), (3.0, 4.0, 0.0), 120)
    with pytest.raises(ValueError, match="rigid transform"):
        feedback(replace(ego, ego_pose_3d=np.diag([2.0, 1.0, 1.0, 1.0])), (3.0, 4.0, 0.0), 120)
