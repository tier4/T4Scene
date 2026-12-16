"""Check the planar measurements shared by the two installed ROS 2 packages."""

from pathlib import Path

import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory
from t4scene.data.ego import EgoStatus
from t4scene_generation import SceneBuilder
from t4scene_ros import feedback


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
    odom, steering, accel = feedback(ego, ego.ego_pose, timestamp_ns)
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
