"""Check measurements shared by the two installed ROS 2 packages."""

from pathlib import Path

import numpy as np
import pytest
import rosbag2_py
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import AccelWithCovarianceStamped
from rclpy.serialization import serialize_message
from t4scene.data.ego import EgoStatus
from t4scene_generation import SceneBuilder
from t4scene_ros import (
    from_acceleration,
    from_ego_feedback,
    from_odometry,
    from_steering_report,
    stamp,
    to_acceleration,
    to_ego_feedback,
    to_odometry,
    to_steering_report,
)

CONFIGS = Path(get_package_share_directory("t4scene_generation")) / "configs"
MS = 1_000_000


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

    builder = SceneBuilder(CONFIGS / "range.yaml")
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
    builder = SceneBuilder(CONFIGS / "range.yaml")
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


def _turning_odometry(ns, yaw):
    ego = EgoStatus.from_planar(
        ego_pose=np.array([0.0, 0.0, yaw]),
        ego_velocity=np.zeros(2),
        angular_velocity_3d=np.array([0.0, 0.0, np.pi / 0.4]),
        odometry_timestamp_ns=ns,
    )
    return to_odometry(ego, ego.ego_pose)


def _body_acceleration(ns):
    msg = AccelWithCovarianceStamped()
    msg.header.frame_id = "base_link"
    msg.header.stamp = stamp(ns)
    msg.accel.accel.linear.x = 2.0
    return msg


@pytest.fixture
def turning_bag(tmp_path):
    # The vehicle turns 90 degrees in 200 ms. The last pose arrives 10 ms late.
    tire = to_steering_report(
        EgoStatus(tire_steering_angle=0.125, tire_steering_timestamp_ns=75 * MS)
    )
    late_tire = to_steering_report(
        EgoStatus(tire_steering_angle=-0.25, tire_steering_timestamp_ns=50 * MS)
    )
    observations = [
        ("odometry", _turning_odometry(0, 0.0), 0),
        ("acceleration", _body_acceleration(50 * MS), 50 * MS),
        ("steering", tire, 75 * MS),
        ("steering", late_tire, 130 * MS),
        ("acceleration", _body_acceleration(150 * MS), 150 * MS),
        ("odometry", _turning_odometry(200 * MS, np.pi / 2), 210 * MS),
    ]
    live = SceneBuilder(CONFIGS / "range.yaml")
    bag = tmp_path / "turn"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = set()
    for component, msg, receipt in observations:
        topic = live.topic(component)
        if topic not in topics:
            msg_type = type(msg)
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=topic,
                    type=f"{msg_type.__module__.split('.')[0]}/msg/{msg_type.__name__}",
                    serialization_format="cdr",
                    **({"id": len(topics)} if hasattr(rosbag2_py.TopicMetadata, "id") else {}),
                )
            )
            topics.add(topic)
        writer.write(topic, serialize_message(msg), receipt)
    del writer  # Humble closes the recording when the writer is destroyed.
    return bag, observations


def test_bag_and_live_rotate_each_measurement_before_resampling(turning_bag):
    bag, observations = turning_bag
    live = SceneBuilder(CONFIGS / "range.yaml")
    for _, msg, receipt in observations:
        assert live.ingest(msg, received_ns=receipt)
    scene = live.build_range("turn")
    replay = SceneBuilder.open_bag(bag, CONFIGS / "range.yaml")
    for builder in (live, replay):
        assert builder.observation_timestamps_ns("steering").tolist() == [50 * MS, 75 * MS]
    assert replay.build_range("turn").to_proto() == scene.to_proto()
    assert scene.ego.acceleration_timestamps_ns.tolist() == [None, 100 * MS, 150 * MS]
    assert scene.ego.tire_steering_timestamps_ns.tolist() == [None, 75 * MS, 75 * MS]
    assert scene.ego.accelerations_3d.mask[0].all()
    assert scene.ego.tire_steering_angles.tolist() == [None, 0.125, 0.125]

    # Each body vector sees its own heading (22.5 and 67.5 degrees).
    a, b = 2 * np.cos(np.pi / 8), 2 * np.sin(np.pi / 8)
    first, last = [msg for component, msg, _ in observations if component == "acceleration"]
    for msg, expected in ((first, [a, b, 0.0]), (last, [b, a, 0.0])):
        assert live.convert(msg).current_frame.ego_status.ego_acceleration_3d == pytest.approx(
            expected
        )
    midpoint = [(a + b) / 2, (a + b) / 2, 0.0]
    assert scene.ego.accelerations_3d[1].tolist() == pytest.approx(midpoint)
    assert scene.ego.accelerations_3d[2].tolist() == pytest.approx([b, a, 0.0])


@pytest.mark.parametrize("preset,future_steps", [("window", 80), ("online", 0)])
def test_late_pose_has_same_visibility_in_bag_and_live_windows(turning_bag, preset, future_steps):
    bag, observations = turning_bag
    profile = CONFIGS / f"{preset}.yaml"
    live = SceneBuilder(profile)
    for component, msg, receipt in observations:
        # Online omits acceleration and rejects steering older than the last accepted stamp.
        rejected = preset == "online" and (
            component == "acceleration" or (component == "steering" and msg.stamp == stamp(50 * MS))
        )
        assert live.ingest(msg, received_ns=receipt) == (not rejected)
    replay = SceneBuilder.open_bag(bag, profile)
    for builder in (live, replay):
        times = builder.observation_timestamps_ns("steering")
        assert times.tolist() == ([75 * MS] if preset == "online" else [50 * MS, 75 * MS])
    assert (
        replay.build_latest_window("turn").to_proto() == live.build_latest_window("turn").to_proto()
    )
    diagonal = np.sqrt(2.0) * np.cos(np.pi / 8)
    for receipt, yaw, acceleration in (
        (200 * MS, 0.0, [2.0, 0.0, 0.0]),
        (210 * MS, np.pi / 4, [diagonal, diagonal, 0.0]),
    ):
        window = replay.build_recorded_window(200 * MS, "turn", received_through_ns=receipt)
        direct = live.build_recorded_window(200 * MS, "turn", received_through_ns=receipt)
        assert window.to_proto() == direct.to_proto()
        bounded = live.build_window(200 * MS, "turn", received_through_ns=receipt)
        assert (
            replay.build_window(200 * MS, "turn", received_through_ns=receipt).to_proto()
            == bounded.to_proto()
        )
        assert len(window.timestamps_ns) == window.current_index + 1 + future_steps
        row = window.frame_at(window.current_index - 1)
        assert row.timestamp_ns == 100 * MS
        assert row.ego_status.ego_pose[2] == pytest.approx(yaw)
        if preset == "online":
            assert window.ego.accelerations_3d is None
            assert bounded.to_proto() == window.to_proto()
        else:
            assert row.ego_status.ego_acceleration_3d.tolist() == pytest.approx(acceleration)
            # Recorded future rows can use the late pose even at the earlier cutoff.
            future = window.current_index + 1
            assert window.ego.odometry_timestamps_ns[future] == 200 * MS
            assert bounded.ego.odometry_timestamps_ns.mask[future] == (receipt == 200 * MS)


@pytest.mark.parametrize("axes,expected", [("body", [0.0, 2.0, 0.0]), ("scene", [2.0, 0.0, 0.0])])
def test_explicit_acceleration_axes_allow_reused_frame_names(axes, expected):
    builder = SceneBuilder(
        {
            "mode": "range",
            "grid": {"interval_ns": 100 * MS},
            "frames": {"scene": "map", "body": "/map"},
            "inputs": {"odometry": "/odom", "acceleration": "/accel"},
            "observations": {"timestamp_order": "sorted"},
            "resampling": {
                "odometry": {"method": "nearest"},
                "acceleration": {"method": "nearest", "options": {"axes": axes}},
            },
        }
    )
    odom = _turning_odometry(0, np.pi / 2)
    accel = _body_acceleration(0)
    odom.child_frame_id = accel.header.frame_id = "map"
    for msg, reader in ((odom, from_odometry), (accel, from_acceleration)):
        with pytest.raises(ValueError, match="distinct"):
            reader(msg, body_frame="/map")
        assert builder.ingest(msg, received_ns=0)
    for scene in (builder.convert(accel), builder.build_range("explicit")):
        assert scene.current_frame.ego_status.ego_acceleration_3d == pytest.approx(expected)


@pytest.mark.parametrize("reader", [from_odometry, from_acceleration, from_steering_report])
def test_invalid_measurement_time_does_not_replace_buffered_observations(reader):
    odom = _turning_odometry(0, 0.0)
    accel = _body_acceleration(0)
    steering = to_steering_report(EgoStatus(tire_steering_angle=0.0, tire_steering_timestamp_ns=0))
    builder = SceneBuilder(CONFIGS / "range.yaml")
    for msg in (odom, accel, steering):
        assert builder.ingest(msg, received_ns=0)
    before = builder.build_range("valid").to_proto()
    bad = {from_odometry: odom, from_acceleration: accel, from_steering_report: steering}[reader]
    time = bad.stamp if bad is steering else bad.header.stamp
    time.nanosec = 1_000_000_000
    for convert in (reader, builder.convert):
        with pytest.raises(ValueError, match="invalid ROS nanoseconds"):
            convert(bad)
    assert not builder.ingest(bad, received_ns=1)
    assert builder.build_range("valid").to_proto() == before
