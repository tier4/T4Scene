"""Check measurements shared by the two installed ROS 2 packages."""

from pathlib import Path

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory
from t4scene.data.ego import EgoStatus
from t4scene_generation import SceneBuilder
from t4scene_ros import (
    from_ego_feedback,
    to_acceleration,
    to_ego_feedback,
    to_odometry,
    to_steering_report,
)


def test_feedback_round_trips_through_scene_builder():
    timestamp_ns = 12_345_678_901
    ego = EgoStatus.from_planar(
        ego_pose=np.array([7.5, -3.0, 0.7]),
        ego_velocity=np.array([4.0, -1.5]),
        ego_acceleration=np.array([-0.5, 2.0]),
        angular_velocity_3d=np.array([0.0, 0.0, -0.25]),
        tire_steering_angle=0.12,
        odometry_timestamp_ns=timestamp_ns,
        acceleration_timestamp_ns=timestamp_ns,
        tire_steering_timestamp_ns=timestamp_ns,
    )
    odom, steering, accel = to_ego_feedback(ego, ego.ego_pose, timestamp_ns)
    assert odom.header.frame_id == "map"
    assert odom.child_frame_id == accel.header.frame_id == "base_link"

    configs = Path(get_package_share_directory("t4scene_generation")) / "configs"
    builder = SceneBuilder(configs / "range.yaml")
    for message in (odom, steering, accel):
        assert builder.ingest(message, received_ns=timestamp_ns + 1_000)
    restored = builder.build_range("feedback").current_frame.ego_status

    assert restored.ego_pose == pytest.approx(ego.ego_pose)
    assert restored.ego_velocity == pytest.approx(ego.ego_velocity)
    assert restored.ego_acceleration == pytest.approx(ego.ego_acceleration)
    assert restored.yaw_rate == pytest.approx(ego.yaw_rate)
    assert restored.tire_steering_angle == pytest.approx(ego.tire_steering_angle)
    assert restored.odometry_timestamp_ns == timestamp_ns
    assert restored.acceleration_timestamp_ns == timestamp_ns
    assert restored.tire_steering_timestamp_ns == timestamp_ns


def test_single_message_conversion_and_window_agree_on_3d_motion():
    ego = EgoStatus(
        ego_pose_3d=np.array(
            [
                [0.0, 0.0, 1.0, 7.0],
                [0.0, 1.0, 0.0, 3.0],
                [-1.0, 0.0, 0.0, 4.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
        ego_velocity_3d=np.array([1.0, -2.0, 4.0]),
        angular_velocity_3d=np.array([0.0, 0.0, 0.5]),
        position_covariance_3d=np.diag([0.2, 0.3, 0.4]),
        ego_acceleration_3d=np.array([-2.0, 3.0, 1.0]),
        tire_steering_angle=-0.125,
        odometry_timestamp_ns=100,
        acceleration_timestamp_ns=100,
        tire_steering_timestamp_ns=100,
    )
    odom, steering, accel = to_odometry(ego), to_steering_report(ego), to_acceleration(ego)
    direct = from_ego_feedback(odom, steering, accel)
    configs = Path(get_package_share_directory("t4scene_generation")) / "configs"
    builder = SceneBuilder(configs / "range.yaml")
    for message in (odom, steering, accel):
        assert builder.ingest(message, received_ns=120)
    window = builder.build_range("one-row").current_frame.ego_status
    for message, fields in (
        (odom, ("ego_pose_3d", "ego_velocity_3d", "angular_velocity_3d", "position_covariance_3d")),
        (steering, ("tire_steering_angle",)),
        (accel, ("ego_acceleration_3d",)),
    ):
        single = builder.convert(message).current_frame.ego_status
        for name in fields:
            expected = pytest.approx(getattr(direct, name))
            assert getattr(single, name) == expected
            assert getattr(window, name) == expected
