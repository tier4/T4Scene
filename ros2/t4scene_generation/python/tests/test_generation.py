"""Consume the installed generator using ROS messages and a recorded CDR stream."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from uuid import UUID

from ament_index_python.packages import get_package_share_directory
from autoware_vehicle_msgs.msg import SteeringReport, TurnIndicatorsReport
from autoware_perception_msgs.msg import (
    ObjectClassification,
    Shape,
    TrackedObjects,
    TrackedObject,
    TrafficLightGroupArray,
    TrafficLightGroup,
    TrafficLightElement,
)
from autoware_planning_msgs.msg import LaneletRoute, LaneletSegment, LaneletPrimitive
from geometry_msgs.msg import AccelWithCovarianceStamped
from nav_msgs.msg import Odometry
import numpy as np
import pytest
from rclpy.serialization import serialize_message
import rosbag2_py

from t4scene_generation import (
    LEGACY_VEHICLE_BOX_EXPANSION,
    SceneBuilder,
    _native,
    convert_perception_output,
    convert_tracked_objects,
)


CONFIGS = Path(get_package_share_directory("t4scene_generation")) / "configs"
STEP = 100_000_000
# Jazzy requires a numeric topic ID, which Humble's metadata does not expose.
TOPIC_METADATA_ID = {"id": 0} if hasattr(rosbag2_py.TopicMetadata, "id") else {}


def odometry(index):
    msg = Odometry()
    msg.header.frame_id = "map"
    msg.child_frame_id = "base_link"
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(index * STEP, 10**9)
    msg.pose.pose.orientation.w = 1.0
    msg.pose.pose.position.x = float(index)
    return msg


def test_monotonic_odometry_warns_and_can_start_a_new_epoch(capfd):
    builder = SceneBuilder(CONFIGS / "online.yaml")
    assert builder.ingest(odometry(100), 100 * STEP)
    assert not builder.ingest(odometry(100), 101 * STEP)
    assert not builder.ingest(odometry(1), 102 * STEP)
    scene = builder.build_latest_window("old-epoch")
    assert int(scene.timestamps_ns[scene.current_index]) == 100 * STEP
    warning = capfd.readouterr().err
    assert warning.count("Rejected odometry") == 1
    assert "did not advance past" in warning
    assert "Call reset()" in warning

    builder.reset()
    assert builder.ingest(odometry(1), 103 * STEP)
    scene = builder.build_latest_window("new-epoch")
    assert int(scene.timestamps_ns[scene.current_index]) == STEP


def test_monotonic_odometry_warns_after_pruning_the_buffer(capfd):
    builder = SceneBuilder(CONFIGS / "online.yaml")
    assert builder.ingest(odometry(100), 100 * STEP)
    builder.discard_before(101 * STEP)
    assert not builder.ingest(odometry(1), 102 * STEP)
    assert "precedes discard cutoff" in capfd.readouterr().err
    builder.reset()
    assert builder.ingest(odometry(1), 103 * STEP)


def test_tracks_as_annotations_or_output_snapshots():
    for mode in ("window", "range"):
        builder = SceneBuilder(CONFIGS / f"{mode}.yaml")
        for i in range(3):
            assert builder.ingest(odometry(i), i * STEP)
        empty = TrackedObjects()
        empty.header.frame_id = "map"
        empty.header.stamp.nanosec = STEP
        assert builder.ingest(empty, STEP)
        later = STEP + STEP // 2
        empty.header.stamp.nanosec = later
        assert builder.ingest(empty, later)
        args = (STEP, "drive") if mode == "window" else ("drive",)
        default_scene = getattr(builder, f"build_{mode}")(*args)
        default_pair, _ = getattr(builder, f"build_{mode}_with_outputs")(*args)
        assert default_pair.annotations is not None
        assert default_pair.to_proto() == default_scene.to_proto()
        for include in (True, False):
            scene = getattr(builder, f"build_{mode}")(*args, include_annotations=include)
            paired, outputs = getattr(builder, f"build_{mode}_with_outputs")(
                *args, include_annotations=include
            )
            assert scene.to_proto() == paired.to_proto()
            assert "outputs" not in scene.to_proto().DESCRIPTOR.fields_by_name
            if include:
                sample_rows = (scene.timestamps_ns >= 0) & (scene.timestamps_ns <= 2 * STEP)
                assert scene.annotations.available[sample_rows].tolist() == [
                    False,
                    True,
                    True,
                ]
                assert scene.scene_metadata.object_annotation_source == "online"
            else:
                assert scene.annotations is None
            assert outputs.meta.scene_id == "drive"
            assert [row.timestamp_ns for row in outputs.outputs] == (
                [STEP] if mode == "window" else [STEP, later]
            )
            objects = outputs.outputs[0].as_objects(
                source_label_names=outputs.meta.source_label_names
            )
            assert len(objects) == 0


def test_single_message_conversion_collapses_exact_copies_and_rejects_conflicts():
    builder = SceneBuilder(CONFIGS / "window.yaml")
    first = TrackedObject()
    msg = TrackedObjects(objects=[first])
    msg.header.frame_id = "map"
    assert builder.ingest(msg, 0)

    msg.header.stamp.nanosec = STEP
    msg.objects = [first, TrackedObject()]
    assert len(builder.convert(msg).current_frame.annotations) == 1
    scene, outputs = builder.convert_with_outputs(msg)
    assert len(scene.current_frame.annotations) == 1
    assert len(outputs.outputs[0].boxes.objects.positions) == 1
    assert len(convert_perception_output(msg).boxes.objects.positions) == 1
    assert len(convert_tracked_objects(msg)) == 1

    msg.objects[1].kinematics.pose_with_covariance.pose.position.x = 1.0
    for convert in (
        builder.convert,
        builder.convert_with_outputs,
        convert_perception_output,
        convert_tracked_objects,
    ):
        with pytest.raises(ValueError, match="duplicate tracked object ID"):
            convert(msg)


def test_recording_check_accepts_a_conflicting_first_track_batch(tmp_path):
    from check_recording import check_recording

    builder = SceneBuilder(CONFIGS / "online.yaml")
    annotations = TrackedObjects(objects=[TrackedObject(), TrackedObject()])
    annotations.header.frame_id = "map"
    annotations.header.stamp.nanosec = STEP
    annotations.objects[1].kinematics.pose_with_covariance.pose.position.x = 1.0
    bag = tmp_path / "duplicate_track"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    for component, ros_type in (
        ("annotations", "autoware_perception_msgs/msg/TrackedObjects"),
        ("odometry", "nav_msgs/msg/Odometry"),
    ):
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                name=builder.topic(component),
                type=ros_type,
                serialization_format="cdr",
                **TOPIC_METADATA_ID,
            )
        )
    writer.write(builder.topic("annotations"), serialize_message(annotations), STEP)
    for i in (1, 2, 3):
        writer.write(builder.topic("odometry"), serialize_message(odometry(i)), i * STEP)
    del writer

    check_recording(bag)


def write_sqlite_snapshot(bag, messages, received_ns):
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    for topic, ros_type, msg in messages:
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                name=topic, type=ros_type, serialization_format="cdr", **TOPIC_METADATA_ID
            )
        )
        writer.write(topic, serialize_message(msg), received_ns)
    del writer  # Humble closes the recording on writer destruction.


def test_open_bag_uses_profile_dictionary_and_box_expansion(tmp_path):
    profile = {
        "mode": "window",
        "grid": {"interval_ns": STEP, "history_steps": 1, "future_steps": 0},
        "frames": {"scene": "map", "body": "base_link"},
        "inputs": {"odometry": "/sim/odom", "annotations": "/sim/tracks"},
        "observations": {"timestamp_order": "sorted", "visibility": "decision_snapshot"},
        "resampling": {
            "odometry": {"method": "nearest"},
            "annotations": {"method": "previous", "max_age_ns": STEP},
        },
    }
    car = TrackedObject(
        classification=[ObjectClassification(label=ObjectClassification.CAR, probability=1.0)]
    )
    car.shape.dimensions.x, car.shape.dimensions.y, car.shape.dimensions.z = 4.0, 2.0, 1.0
    objects = TrackedObjects(objects=[car])
    objects.header.frame_id = "map"
    bag = tmp_path / "sim"
    write_sqlite_snapshot(
        bag,
        [
            ("/sim/tracks", "autoware_perception_msgs/msg/TrackedObjects", objects),
            ("/sim/odom", "nav_msgs/msg/Odometry", odometry(0)),
        ],
        received_ns=0,
    )

    builder = SceneBuilder.open_bag(bag, profile, box_expansion=LEGACY_VEHICLE_BOX_EXPANSION)
    scene = builder.build_recorded_window(0, "sim")
    assert scene.timestamps_ns.tolist() == [-STEP, 0]
    np.testing.assert_allclose(scene.current_frame.annotations.boxes.dimensions[0], [2.36, 4, 1])
    with pytest.raises(OverflowError, match="clock offset"):
        SceneBuilder.open_bag(bag, profile, clock_offset_ns=-(2**63))
    with pytest.raises(ValueError, match="outside ROS Time range"):
        SceneBuilder.open_bag(bag, profile, clock_offset_ns=2**62)


def test_open_bag_rejects_receipt_overflow_with_valid_measurement(tmp_path):
    bag = tmp_path / "late_receipt"
    config = CONFIGS / "window.yaml"
    topic = SceneBuilder(config).topic("odometry")
    max_ns = np.iinfo(np.int64).max
    write_sqlite_snapshot(
        bag, [(topic, "nav_msgs/msg/Odometry", odometry(0))], received_ns=max_ns - 1
    )

    builder = SceneBuilder.open_bag(bag, config, clock_offset_ns=-1)
    before = builder.build_window(1, "before", received_through_ns=max_ns - 1)
    assert before.ego.odometry_timestamps_ns.mask[before.current_index]
    at_limit = builder.build_window(1, "at-limit", received_through_ns=max_ns)
    assert at_limit.current_frame.ego_status.odometry_timestamp_ns == 1
    with pytest.raises(OverflowError, match="clock offset"):
        SceneBuilder.open_bag(bag, config, clock_offset_ns=-2)


@pytest.mark.parametrize("previous_shape", [Shape.BOUNDING_BOX, Shape.CYLINDER, Shape.POLYGON])
def test_duplicate_track_keeps_winning_detection_and_scores(previous_shape):
    builder = SceneBuilder(CONFIGS / "window.yaml")

    def track(x, label, score, existence):
        obj = TrackedObject(
            classification=[ObjectClassification(label=label, probability=score)],
            existence_probability=existence,
        )
        obj.kinematics.pose_with_covariance.pose.position.x = x
        return obj

    previous = track(0.0, ObjectClassification.CAR, 1.0, 1.0)
    previous.shape.type = previous_shape
    msg = TrackedObjects(objects=[previous])
    msg.header.frame_id = "map"
    assert builder.ingest(msg, 0)
    empty = TrackedObjects()
    empty.header.frame_id = "map"
    empty.header.stamp.nanosec = STEP // 2
    assert builder.ingest(empty, STEP // 2)
    assert builder.ingest(odometry(1), STEP)
    msg.header.stamp.nanosec = STEP
    msg.objects = [
        track(20.0, ObjectClassification.PEDESTRIAN, 0.25, 0.125),
        track(1.0, ObjectClassification.CAR, 0.75, 0.875),
        track(1.0, ObjectClassification.CAR, 0.75, 0.875),
    ]
    assert builder.ingest(msg, STEP)
    for include in (True, False):
        scene, outputs = builder.build_recorded_window_with_outputs(
            STEP, "duplicate", include_annotations=include
        )
        assert outputs.meta.scene_id == scene.scene_metadata.scene_id == "duplicate"
        assert [row.timestamp_ns for row in outputs.outputs] == [STEP]
        boxes = outputs.outputs[0].boxes
        assert boxes.objects.positions[:, 0].tolist() == [1.0]
        assert boxes.objects.labels.tolist() == [2]
        assert boxes.label_probabilities.tolist() == [0.75]
        assert boxes.existence_probabilities.tolist() == [0.875]
        if include:
            assert scene.current_frame.annotations.boxes.labels.tolist() == [2]
            assert scene.scene_metadata.object_annotation_source == "online"
        else:
            assert scene.annotations is None


def test_generated_scene_ids():
    from t4scene import SceneMetadata

    tracks = TrackedObjects()
    tracks.header.frame_id = "map"
    builder = SceneBuilder(CONFIGS / "window.yaml")
    assert builder.ingest(odometry(0), 0)

    ids = []
    for scene in (
        builder.convert(tracks),
        builder.convert(tracks, ""),
        builder.convert(odometry(0)),
    ):
        ids.append(scene.scene_metadata.scene_id)
    for scene, outputs in (
        builder.convert_with_outputs(tracks),
        builder.build_window_with_outputs(0, ""),
        builder.build_latest_window_with_outputs(),
        builder.build_recorded_window_with_outputs(0),
    ):
        ids.append(scene.scene_metadata.scene_id)
        assert outputs.meta.scene_id == ids[-1]

    range_builder = SceneBuilder(CONFIGS / "range.yaml")
    assert range_builder.ingest(odometry(0), 0)
    scene, outputs = range_builder.build_range_with_outputs()
    ids.append(scene.scene_metadata.scene_id)
    assert outputs.meta.scene_id == ids[-1]
    assert all(UUID(value).version == 4 and str(UUID(value)) == value for value in ids)
    assert len(set(ids)) == len(ids)

    meta = SceneMetadata("drive/window", recording_id="drive", object_annotation_source="simulator")
    assert builder.convert(tracks, meta).scene_metadata == meta
    assert builder.convert(odometry(0), "my-id").scene_metadata.scene_id == "my-id"


def test_simulator_ground_truth_preserves_explicit_source():
    from t4scene import SceneMetadata

    builder = SceneBuilder(CONFIGS / "range.yaml")
    assert builder.ingest(odometry(0), 0)
    truth = TrackedObjects()
    truth.header.frame_id = "map"
    assert builder.ingest(truth, 0)
    meta = SceneMetadata("sim-scene", object_annotation_source="simulator")
    scene = builder.build_range(meta)
    assert scene.scene_metadata.object_annotation_source == "simulator"
    assert scene.annotations.available.tolist() == [True]


class InstalledGenerationTest(unittest.TestCase):
    def test_observation_helpers_return_sorted_unique_numpy_snapshots(self):
        builder = SceneBuilder(CONFIGS / "window.yaml")
        stamps = builder.observation_timestamps_ns("odometry")
        positions = builder.odometry_positions()
        self.assertIsInstance(stamps, np.ndarray)
        self.assertEqual((stamps.dtype, stamps.shape), (np.int64, (0,)))
        self.assertIsInstance(positions, np.ndarray)
        self.assertEqual((positions.dtype, positions.shape), (np.float64, (0, 3)))

        for stamp, receipt, x in ((12, 20, 12.0), (10, 17, 14.0), (10, 16, 15.0)):
            msg = odometry(stamp)
            msg.pose.pose.position.x = x
            self.assertTrue(builder.ingest(msg, receipt * STEP))
        stamps = builder.observation_timestamps_ns("odometry")
        positions = builder.odometry_positions()
        self.assertEqual((stamps.dtype, stamps.shape), (np.int64, (2,)))
        self.assertEqual((positions.dtype, positions.shape), (np.float64, (2, 3)))
        builder.reset()
        np.testing.assert_array_equal(stamps, [10 * STEP, 12 * STEP])
        np.testing.assert_array_equal(positions, [[14.0, 0.0, 0.0], [12.0, 0.0, 0.0]])

    def test_recorded_window_can_set_its_input_receipt_cutoff(self):
        builder = SceneBuilder(CONFIGS / "window.yaml")
        anchor = 40 * STEP
        self.assertTrue(builder.ingest(odometry(40), 41 * STEP))
        self.assertTrue(builder.ingest(odometry(43), 45 * STEP))
        for stamp, receipt, angle in ((39, 39, 0.25), (40, 42, 0.5)):
            msg = SteeringReport(steering_tire_angle=angle)
            msg.stamp = odometry(stamp).header.stamp
            self.assertTrue(builder.ingest(msg, receipt * STEP))

        default = builder.build_recorded_window(anchor, "odometry-receipt")
        self.assertEqual(default.ego.tire_steering_angles[default.current_index], 0.25)
        explicit = builder.build_recorded_window(
            anchor, "decision-receipt", received_through_ns=42 * STEP
        )
        row = explicit.current_index
        self.assertEqual(explicit.ego.tire_steering_angles[row], 0.5)
        self.assertEqual(explicit.ego.odometry_timestamps_ns[row + 3], 43 * STEP)

        bounded = builder.build_window(anchor, "bounded", received_through_ns=42 * STEP)
        self.assertTrue(bounded.ego.odometry_timestamps_ns.mask[row + 3])

    def test_recorded_window_traffic_lights_use_later_arrivals_only_in_future(self):
        template = (
            (CONFIGS / "online.yaml").read_text().replace("future_steps: 0", "future_steps: 1")
        )
        for method, current, future in (
            ("previous", [1], [4]),
            ("previous_per_group", [1, 2], [4, 1, 3, 2]),
        ):
            with self.subTest(method=method), TemporaryDirectory() as directory:
                path = Path(directory) / "window.yaml"
                path.write_text(template.replace("method: previous_per_group", f"method: {method}"))
                builder = SceneBuilder(path)
                self.assertTrue(builder.ingest(odometry(40), 40 * STEP))
                self.assertTrue(builder.ingest(odometry(41), 41 * STEP))
                for stamp, received, group in ((39, 39, 2), (40, 40, 1), (39, 41, 3), (41, 42, 4)):
                    msg = TrafficLightGroupArray(
                        traffic_light_groups=[TrafficLightGroup(traffic_light_group_id=group)]
                    )
                    msg.stamp.sec, msg.stamp.nanosec = divmod(stamp * STEP, 10**9)
                    self.assertTrue(builder.ingest(msg, received * STEP))
                scene = builder.build_recorded_window(40 * STEP, "recorded")
                self.assertEqual(scene.current_frame.traffic_lights.group_ids.tolist(), current)
                self.assertEqual(
                    scene.frame_at(scene.current_index + 1).traffic_lights.group_ids.tolist(),
                    future,
                )

    def test_native_binding_checks_cdr_header_length(self):
        builder = _native.Builder(CONFIGS / "online.yaml")
        for size in range(4):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "truncated CDR"):
                builder.ingest_odometry(bytes(size), 0)

    def test_unconfigured_input_is_discarded(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        self.assertTrue(builder.topic("odometry"))
        self.assertEqual(builder.topic("acceleration"), "")
        with self.assertRaisesRegex(ValueError, "unknown ROS2 input component: odom"):
            builder.topic("odom")
        accel = AccelWithCovarianceStamped()
        accel.header.frame_id = "map"
        accel.accel.accel.linear.x = 2.0
        self.assertFalse(builder.ingest(accel, 0))
        self.assertEqual(builder.convert(accel).ego.accelerations_3d[0].tolist(), [2.0, 0.0, 0.0])
        self.assertTrue(builder.ingest(odometry(0), 0))
        scene = builder.build_latest_window("unconfigured-input")
        self.assertIsNone(scene.ego.accelerations_3d)

    def test_custom_grid(self):
        template = (CONFIGS / "online.yaml").read_text()
        with TemporaryDirectory() as directory:
            config = Path(directory) / "custom.yaml"
            config.write_text(template.replace("history_steps: 36", "history_steps: 0"))
            builder = SceneBuilder(config)
            builder.ingest(odometry(2), 2 * STEP)
            times = builder.build_latest_window("single").timestamps_ns
            self.assertEqual(times.tolist(), [2 * STEP])
            for original, invalid in (
                ("interval_ns: 100000000", "interval_ns: 0"),
                ("history_steps: 36", "history_steps: -1"),
                ("history_steps: 36", "history_steps: 4294967296"),
                ("future_steps: 0", "future_steps: 0, future_steps: 3"),
                ("mode: window", "mode: range"),
                ("validate_scene: false", "validate_scene: null"),
                ("validate_scene: false", "validate_scene: invalid"),
                (
                    "indicator: {method: previous, max_age_ns: 200000000}",
                    "indicator: {method: previous, max_age_ns: 200000000, options: {axes: body}}",
                ),
                ("mode: window", "mode: window\nunknown: false"),
            ):
                with self.subTest(invalid=invalid):
                    config.write_text(template.replace(original, invalid))
                    with self.assertRaises(ValueError):
                        SceneBuilder(config)

    def test_window_presets_interpolate_observed_history(self):
        for preset in ("online.yaml", "window.yaml"):
            with self.subTest(preset=preset):
                builder = SceneBuilder(CONFIGS / preset)
                for index, angle in ((10, 0.0), (14, 0.5)):
                    motion = odometry(index)
                    steer = SteeringReport(steering_tire_angle=angle)
                    steer.stamp = motion.header.stamp
                    builder.ingest(motion, index * STEP)
                    builder.ingest(steer, index * STEP)
                scene = builder.build_latest_window("observed")
                before_first = scene.current_index - 5
                self.assertTrue(scene.ego.tire_steering_angles.mask[before_first])
                self.assertTrue(scene.ego.tire_steering_timestamps_ns.mask[before_first])
                after_last = builder.build_window(16 * STEP, "held")
                held = after_last.current_index
                self.assertAlmostEqual(float(after_last.ego.tire_steering_angles[held]), 0.5)
                self.assertEqual(int(after_last.ego.tire_steering_timestamps_ns[held]), 14 * STEP)
                row = scene.current_index - 2
                self.assertEqual(int(scene.timestamps_ns[row]), 12 * STEP)
                self.assertAlmostEqual(float(scene.ego.poses_3d[row, 0, 3]), 12.0)
                self.assertAlmostEqual(float(scene.ego.tire_steering_angles[row]), 0.25)
                self.assertEqual(int(scene.ego.tire_steering_timestamps_ns[row]), 12 * STEP)

    def test_odometry_interpolates_between_opposite_finite_extremes(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        for index, x in ((0, -sys.float_info.max), (2, sys.float_info.max)):
            motion = odometry(index)
            motion.pose.pose.position.x = x
            self.assertTrue(builder.ingest(motion, index * STEP))
        scene = builder.build_latest_window("midpoint")
        self.assertEqual(scene.ego.poses_3d[scene.current_index - 1, 0, 3], 0.0)
        scene.validate()

    def test_window_anchor_visibility_and_late_arrivals(self):
        for preset in ("online", "window"):
            with self.subTest(preset=preset):
                builder = SceneBuilder(CONFIGS / f"{preset}.yaml")
                for index in (9, 11):
                    builder.ingest(odometry(index), index * STEP)
                anchor = 10 * STEP
                scene = builder.build_window(anchor, "anchor")
                row = scene.current_index
                self.assertEqual(int(scene.ego.odometry_timestamps_ns[row]), 9 * STEP)
                self.assertEqual(float(scene.ego.poses_3d[row, 0, 3]), 9.0)
                self.assertTrue(scene.ego.odometry_timestamps_ns.mask[row - 2])
                if preset == "window":
                    self.assertEqual(int(scene.ego.odometry_timestamps_ns[row + 1]), 11 * STEP)

                accepted = builder.ingest(odometry(10), 12 * STEP)
                self.assertEqual(accepted, preset == "window")
                rebuilt = builder.build_window(anchor, "late")
                expected_stamp = anchor if accepted else 9 * STEP
                self.assertEqual(int(rebuilt.ego.odometry_timestamps_ns[row]), expected_stamp)

    def test_acceleration_axes_use_the_header_or_an_override(self):
        template = (CONFIGS / "window.yaml").read_text()
        declared = "    options: {axes: body}\n"
        self.assertIn(declared, template)
        motion = odometry(10)
        motion.pose.pose.orientation.z = 2**-0.5
        motion.pose.pose.orientation.w = 2**-0.5
        accel = AccelWithCovarianceStamped()
        accel.header.stamp = motion.header.stamp
        accel.accel.accel.linear.x = 2.0
        with TemporaryDirectory() as directory:
            config = Path(directory) / "axes.yaml"
            for options, frame_id, expected in (
                (declared, "map", (0.0, 2.0)),
                ("    options: {axes: scene}\n", "base_link", (2.0, 0.0)),
                ("", "map", (2.0, 0.0)),
                ("    options: {}\n", "/base_link", (0.0, 2.0)),
            ):
                with self.subTest(options=options, frame_id=frame_id):
                    config.write_text(template.replace(declared, options))
                    builder = SceneBuilder(config)
                    accel.header.frame_id = frame_id
                    self.assertTrue(builder.ingest(motion, 10 * STEP))
                    self.assertTrue(builder.ingest(accel, 10 * STEP))
                    scene = builder.build_window(10 * STEP, "axes")
                    value = scene.ego.accelerations_3d[scene.current_index]
                    self.assertAlmostEqual(float(value[0]), expected[0])
                    self.assertAlmostEqual(float(value[1]), expected[1])
                    single = builder.convert(accel).ego.accelerations_3d[0]
                    self.assertAlmostEqual(float(single[0]), expected[0])
                    self.assertAlmostEqual(float(single[1]), expected[1])

            config.write_text(template.replace(declared, ""))
            builder = SceneBuilder(config)
            for unknown in ("", "sensor"):
                with self.subTest(unknown=unknown):
                    accel.header.frame_id = unknown
                    self.assertFalse(builder.ingest(accel, 10 * STEP))
                    with self.assertRaisesRegex(ValueError, "configured Scene or body frame"):
                        builder.convert(accel)

            config.write_text(template.replace(declared, "    options: {axes: header}\n"))
            with self.assertRaisesRegex(ValueError, "resampling.acceleration.options.axes"):
                SceneBuilder(config)

    def test_window_acceleration_holds_only_fresh_previous_measurements(self):
        with TemporaryDirectory() as directory:
            # Scene-axis samples need no odometry, which isolates the hold rule.
            config = Path(directory) / "scene_axes.yaml"
            config.write_text(
                (CONFIGS / "window.yaml").read_text().replace("axes: body", "axes: scene")
            )
            builder = SceneBuilder(config)
        for index, value in ((9, 2.0), (11, 4.0)):
            msg = AccelWithCovarianceStamped()
            msg.header.frame_id = "map"
            msg.header.stamp = odometry(index).header.stamp
            msg.accel.accel.linear.x = value
            self.assertTrue(builder.ingest(msg, index * STEP))

        scene = builder.build_window(10 * STEP, "decision")
        row = scene.current_index
        stamps = scene.ego.acceleration_timestamps_ns
        self.assertTrue(stamps.mask[row - 2])
        self.assertEqual(int(stamps[row]), 9 * STEP)
        self.assertEqual(float(scene.ego.accelerations_3d[row, 0]), 2.0)
        self.assertEqual(int(stamps[row + 1]), 11 * STEP)

        scene = builder.build_window(13 * STEP, "hold-limit")
        row = scene.current_index
        self.assertEqual(int(scene.ego.acceleration_timestamps_ns[row]), 11 * STEP)
        self.assertEqual(float(scene.ego.accelerations_3d[row, 0]), 4.0)
        self.assertEqual(int(scene.ego.acceleration_timestamps_ns[row - 3]), 10 * STEP)
        self.assertEqual(float(scene.ego.accelerations_3d[row - 3, 0]), 3.0)
        self.assertTrue(scene.ego.acceleration_timestamps_ns.mask[row + 1])
        self.assertTrue(scene.ego.accelerations_3d.mask[row + 1].all())

    def test_live_window(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        for index in range(37):
            self.assertTrue(builder.ingest(odometry(index), index * STEP))
        steer = SteeringReport(steering_tire_angle=0.5)
        steer.stamp.sec, steer.stamp.nanosec = divmod(36 * STEP, 10**9)
        self.assertTrue(builder.ingest(steer, 36 * STEP + 1))
        window = builder.build_latest_window("live")
        self.assertEqual((len(window.timestamps_ns), window.current_index), (37, 36))
        self.assertEqual(window.current_frame.ego_status.tire_steering_angle, 0.5)
        window.validate()
        replay = builder.build_window(36 * STEP, "live", received_through_ns=36 * STEP)
        self.assertIsNone(replay.current_frame.ego_status.tire_steering_angle)

    def test_range_defaults_and_paired_inputs(self):
        profile = {
            "mode": "range",
            "grid": {"interval_ns": STEP},
            "frames": {"scene": "map", "body": "base_link"},
            "inputs": {"odometry": "vehicle/odom"},
            "observations": {"timestamp_order": "sorted"},
            "resampling": {"odometry": {"method": "nearest"}},
        }
        self.assertEqual(SceneBuilder(profile).topic("odometry"), "vehicle/odom")
        profile["grid"].update(first_row="first_reference_in_range", reference_input="odometry")
        profile["observations"]["visibility"] = "all_observations"
        self.assertTrue(SceneBuilder(profile).ingest(odometry(0), 0))
        profile["grid"]["reference_input"] = "steering"
        with self.assertRaisesRegex(ValueError, "range requires"):
            SceneBuilder(profile)
        del profile["grid"]["reference_input"]
        profile["inputs"]["steering"] = "/steering"
        with self.assertRaisesRegex(ValueError, r"inputs.steering and resampling.steering"):
            SceneBuilder(profile)
        del profile["inputs"]["steering"]
        profile["inputs"]["odometry"] = "bad topic"
        with self.assertRaisesRegex(ValueError, "bad topic"):
            SceneBuilder(profile)

    def test_vehicle_box_expansion_in_message_frame(self):
        obj = TrackedObject()
        obj.shape.dimensions.x, obj.shape.dimensions.y = 4.0, 2.0
        obj.classification = [
            ObjectClassification(label=ObjectClassification.TRUCK, probability=1.0)
        ]
        k = obj.kinematics
        k.orientation_availability = k.SIGN_UNKNOWN
        k.pose_with_covariance.pose.orientation.w = 1.0
        k.twist_with_covariance.twist.linear.x = -1.0
        msg = TrackedObjects(objects=[obj])
        msg.header.frame_id = "map"
        tf = np.array(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [-1.0, 0.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        boxes = convert_tracked_objects(
            msg, scene_from_message=tf, box_expansion=LEGACY_VEHICLE_BOX_EXPANSION
        ).boxes
        np.testing.assert_allclose(boxes.dimensions[0], [2.4, 4.38, 0.0])
        np.testing.assert_allclose(boxes.positions[0], [1.0, 2.0, 3.19])
        np.testing.assert_allclose(boxes.velocities[0], [0.0, 0.0], atol=1e-14)
        builder = SceneBuilder(CONFIGS / "online.yaml", box_expansion=LEGACY_VEHICLE_BOX_EXPANSION)
        np.testing.assert_allclose(
            builder.convert(msg).current_frame.annotations.boxes.positions[0],
            [-0.19, 0.0, 0.0],
        )
        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(msg, 0))
        np.testing.assert_allclose(
            builder.build_window(0, "expanded").current_frame.annotations.boxes.dimensions[0],
            boxes.dimensions[0],
        )
        for invalid in (True, False):
            obj.kinematics.orientation_availability = k.AVAILABLE if invalid else k.UNAVAILABLE
            obj.kinematics.pose_with_covariance.pose.orientation.w = 0.0 if invalid else 1.0
            msg.objects = [obj]
            boxes = convert_tracked_objects(msg, box_expansion=LEGACY_VEHICLE_BOX_EXPANSION).boxes
            np.testing.assert_allclose(boxes.dimensions[0], [2.4, 4.0, 0.0])
            np.testing.assert_allclose(boxes.positions[0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            convert_tracked_objects(msg).boxes.dimensions[0], [2.0, 4.0, 0.0]
        )
        with self.assertRaisesRegex(ValueError, "box expansion"):
            SceneBuilder(CONFIGS / "online.yaml", box_expansion={1: (-1.0, 0.0)})

    def test_discrete_tolerance_preserves_age_and_decision_cutoff(self):
        profile = {
            "mode": "window",
            "grid": {"interval_ns": STEP, "history_steps": 1, "future_steps": 1},
            "frames": {"scene": "map", "body": "base_link"},
            "inputs": {"odometry": "/odom", "indicator": "/indicator", "traffic_lights": "/lights"},
            "observations": {"timestamp_order": "sorted", "visibility": "decision_snapshot"},
            "resampling": {
                "odometry": {"method": "nearest"},
                "indicator": {"method": "previous", "max_age_ns": 1000},
                "traffic_lights": {"method": "previous_per_group", "max_age_ns": 1000},
            },
        }
        anchor = 40 * STEP
        for tolerance, present in ((0, False), (1000, True)):
            for key in ("traffic_lights", "indicator"):
                profile["resampling"][key]["timestamp_tolerance_ns"] = tolerance
            builder = SceneBuilder(profile)
            self.assertTrue(builder.ingest(odometry(40), anchor))
            for msg in (TrafficLightGroupArray(), TurnIndicatorsReport(report=2)):
                msg.stamp.sec, msg.stamp.nanosec = divmod(anchor + 500, 10**9)
                self.assertTrue(builder.ingest(msg, anchor + 500))
            self.assertTrue(builder.ingest(odometry(41), anchor + STEP))
            past = builder.build_window(anchor + STEP, "tolerance").frame_at(0)
            self.assertEqual(past.traffic_lights is not None, present)
            self.assertEqual(past.ego_status.turn_indicator is not None, present)
            current = builder.build_recorded_window(anchor, "cutoff").current_frame
            self.assertIsNone(current.traffic_lights)
            self.assertIsNone(current.ego_status.turn_indicator)

    def test_previous_keeps_exact_sample_when_newer_sample_exceeds_max_age(self):
        profile = {
            "mode": "range",
            "grid": {"interval_ns": STEP},
            "frames": {"scene": "map", "body": "base_link"},
            "inputs": {"odometry": "/odom", "indicator": "/indicator"},
            "observations": {"timestamp_order": "sorted"},
            "resampling": {
                "odometry": {"method": "nearest"},
                "indicator": {
                    "method": "previous",
                    "max_age_ns": 1000,
                    "timestamp_tolerance_ns": 2000,
                },
            },
        }
        builder = SceneBuilder(profile)
        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(odometry(1), STEP))
        for stamp, report in (
            (0, TurnIndicatorsReport.ENABLE_LEFT),
            (1500, TurnIndicatorsReport.ENABLE_RIGHT),
        ):
            msg = TurnIndicatorsReport(report=report)
            msg.stamp.nanosec = stamp
            self.assertTrue(builder.ingest(msg, stamp))
        row = builder.build_range("turn").frame_at(0)
        self.assertEqual(row.ego_status.turn_indicator_timestamp_ns, 0)

    def check_recorded_windows(self, path, observations, offset):
        # Compare the indexed bag with direct ingestion on the target clock.
        # A 7 ns offset moves the first measurement just before time zero.
        indexed = SceneBuilder.open_bag(path, CONFIGS / "window.yaml", clock_offset_ns=offset)
        self.assertEqual(
            indexed.observation_timestamps_ns("odometry").tolist(), [-offset, 4 * STEP - offset]
        )
        scan = SceneBuilder(CONFIGS / "window.yaml")
        for _, msg, receipt in deepcopy(observations):
            stamp = msg.header.stamp if hasattr(msg, "header") else msg.stamp
            stamp.sec, stamp.nanosec = divmod(stamp.sec * 10**9 + stamp.nanosec - offset, 10**9)
            self.assertTrue(scan.ingest(msg, receipt - offset))
        for anchor in (0, STEP, 4 * STEP):
            for cutoff in (0, 1, 2, STEP, 4 * STEP):
                with self.subTest(offset=offset, anchor=anchor, cutoff=cutoff):
                    actual = indexed.build_recorded_window_with_outputs(
                        anchor - offset, "parity", received_through_ns=cutoff - offset
                    )
                    expected = scan.build_recorded_window_with_outputs(
                        anchor - offset, "parity", received_through_ns=cutoff - offset
                    )
                    self.assertEqual(actual[0].to_proto(), expected[0].to_proto())
                    self.assertEqual(actual[1].to_proto(), expected[1].to_proto())

    def test_discrete_streams_and_acceleration(self):
        builder = SceneBuilder(CONFIGS / "range.yaml")
        motion = odometry(0)
        motion.pose.pose.orientation.z = 2**-0.5
        motion.pose.pose.orientation.w = 2**-0.5
        # The position block of the row-major 6x6 pose covariance, in the map frame.
        motion.pose.covariance[0], motion.pose.covariance[7] = 0.09, 0.04
        motion.pose.covariance[1] = motion.pose.covariance[6] = 0.02
        motion.pose.covariance[14] = 0.25
        accel = AccelWithCovarianceStamped()
        accel.header.frame_id = "base_link"
        accel.accel.accel.linear.x = 2.0
        turn = TurnIndicatorsReport(report=TurnIndicatorsReport.ENABLE_LEFT)
        obj = TrackedObject()
        obj.shape.dimensions.x = 4.0
        obj.shape.dimensions.y = 2.0
        obj.shape.dimensions.z = 1.0
        obj.kinematics.pose_with_covariance.pose.orientation.w = 1.0
        uncertain = TrackedObject(
            classification=[
                ObjectClassification(label=ObjectClassification.CAR, probability=float("nan")),
            ]
        )
        uncertain.object_id.uuid[0] = 1
        objects = TrackedObjects(objects=[obj, uncertain])
        objects.header.frame_id = "map"
        lights = TrafficLightGroupArray(
            traffic_light_groups=[
                TrafficLightGroup(
                    traffic_light_group_id=17,
                    elements=[TrafficLightElement(color=3, shape=1, status=2, confidence=0.75)],
                )
            ]
        )
        lane = LaneletPrimitive(id=42, primitive_type="lane")
        route = LaneletRoute(segments=[LaneletSegment(preferred_primitive=lane, primitives=[lane])])
        route.header.frame_id = "map"
        route.goal_pose.orientation.w = 1.0
        route.goal_pose.position.x = 9.0
        route.start_pose.orientation.w = 1.0
        route.start_pose.position.x = 3.0
        empty = TrackedObjects()
        empty.header.frame_id = "map"
        empty.header.stamp.nanosec = STEP
        observations = [
            ("odometry", motion, 0),
            ("acceleration", accel, 1),
            ("indicator", turn, 2),
            ("annotations", objects, 2),
            ("traffic_lights", lights, 2),
            ("route", route, 2),
            ("steering", SteeringReport(steering_tire_angle=0.5), 2),
            ("annotations", empty, STEP),
            ("odometry", odometry(4), 4 * STEP),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "all_inputs"
            writer = rosbag2_py.SequentialWriter()
            writer.open(
                rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("", ""),
            )
            topics = set()
            for component, msg, received_ns in observations:
                topic = builder.topic(component)
                if topic not in topics:
                    ros_type = type(msg).__module__.split(".")[0] + "/msg/" + type(msg).__name__
                    writer.create_topic(
                        rosbag2_py.TopicMetadata(
                            name=topic,
                            type=ros_type,
                            serialization_format="cdr",
                            **TOPIC_METADATA_ID,
                        )
                    )
                    topics.add(topic)
                writer.write(topic, serialize_message(msg), received_ns)
                self.assertTrue(builder.ingest(msg, received_ns))
                row = builder.convert(msg)
                if msg is objects:
                    self.assertEqual(
                        row.current_frame.annotations.boxes.labels.tolist(), [None, None]
                    )
                stamp = msg.header.stamp if hasattr(msg, "header") else msg.stamp
                self.assertEqual(row.timestamps_ns.tolist(), [stamp.sec * 10**9 + stamp.nanosec])
            del writer
            scene = builder.build_range("sample")
            output_scene, outputs = SceneBuilder.open_bag(
                path, CONFIGS / "range.yaml"
            ).build_range_with_outputs("sample", include_annotations=False)
            self.assertIsNone(output_scene.annotations)
            by_time = {
                row.timestamp_ns: row.as_objects(source_label_names=outputs.meta.source_label_names)
                for row in outputs.outputs
            }
            selected_times = np.ma.asarray(scene.annotations.timestamps_ns).compressed()
            self.assertEqual(set(by_time), set(selected_times.tolist()))
            for i in range(len(scene.timestamps_ns)):
                annotated = scene.frame_at(i).annotations
                if annotated is None:
                    continue
                observed = by_time[annotated.timestamp_ns]
                self.assertEqual(observed.timestamp_ns, annotated.timestamp_ns)
                self.assertEqual(len(observed), len(annotated))
                if observed.boxes is not None:
                    np.testing.assert_array_equal(observed.boxes.labels, annotated.boxes.labels)
            replay = SceneBuilder.open_bag(path, CONFIGS / "range.yaml")
            self.assertEqual(scene.to_proto(), replay.build_range("sample").to_proto())

            self.check_recorded_windows(path, observations, offset=0)
            self.check_recorded_windows(path, observations, offset=7)
        self.assertFalse(hasattr(scene, "outputs"))
        self.assertEqual(scene.scene_metadata.object_annotation_source, "online")
        self.assertEqual(len(scene.frame_at(1).annotations), 0)
        empty = builder.build_range("sample", start_ns=STEP).current_frame.annotations
        self.assertEqual(len(empty), 0)
        self.assertEqual(scene.current_frame.annotations.boxes.labels.tolist(), [None, None])
        self.assertEqual(
            scene.current_frame.annotations.boxes.dimensions.tolist(),
            [[2.0, 4.0, 1.0], [0.0, 0.0, 0.0]],
        )
        self.assertEqual(scene.traffic_lights.values.group_ids.tolist(), [17, 17, 17, 17])
        self.assertEqual(scene.traffic_lights.values.element_colors.tolist(), [3, 3, 3, 3])
        self.assertEqual(scene.routes.indices.tolist(), [-1, 0, 0, 0, 0])
        self.assertEqual(scene.routes.rows[0].segments[0].preferred_lane_id, 42)
        self.assertEqual(float(scene.goal_poses_3d[4, 0, 3]), 9.0)
        # The route's start pose follows the route: unknown before it is received.
        self.assertEqual(float(scene.start_poses_3d[4, 0, 3]), 3.0)
        self.assertTrue(np.ma.getmaskarray(scene.start_poses_3d)[0].all())
        self.assertEqual(scene.frame_at(4).start_pose_3d[0, 3], 3.0)
        # Only the first odometry message reports a covariance. A row between it and a
        # message without one has no covariance, as has the row of that message.
        covariances = scene.ego.position_covariances_3d
        self.assertEqual(
            covariances[0].tolist(), [[0.09, 0.02, 0.0], [0.02, 0.04, 0.0], [0.0, 0.0, 0.25]]
        )
        self.assertEqual(
            np.ma.getmaskarray(covariances).all(axis=(1, 2)).tolist(),
            [False, True, True, True, True],
        )
        self.assertEqual(int(scene.ego.turn_indicators[0]), 2)
        self.assertEqual(scene.ego.acceleration_timestamps_ns.tolist(), [0, 0, 0, None, None])
        for row in range(3):
            self.assertAlmostEqual(float(scene.ego.accelerations_3d[row, 1]), 2.0)
        self.assertTrue(scene.ego.accelerations_3d.mask[3:].all())

    def test_interleaved_traffic_light_stamps_are_kept_in_every_preset(self):
        def lights(group, stamp_ns):
            element = TrafficLightElement(color=3, shape=1, status=2, confidence=0.75)
            msg = TrafficLightGroupArray(
                traffic_light_groups=[
                    TrafficLightGroup(traffic_light_group_id=group, elements=[element])
                ]
            )
            msg.stamp.sec, msg.stamp.nanosec = divmod(stamp_ns, 10**9)
            return msg

        anchor = 40 * STEP
        for preset in ("online.yaml", "window.yaml", "range.yaml"):
            with self.subTest(preset=preset):
                builder = SceneBuilder(CONFIGS / preset)
                for i in range(125):
                    self.assertTrue(builder.ingest(odometry(i), i * STEP))
                # Two publishers: the later arrivals carry older stamps.
                self.assertTrue(builder.ingest(lights(1, anchor), anchor))
                self.assertTrue(builder.ingest(lights(2, anchor - STEP // 2), anchor + 1))
                self.assertTrue(builder.ingest(lights(3, anchor - STEP), anchor + 2))
                self.assertTrue(builder.ingest(lights(4, anchor - 3 * STEP), anchor + 3))
                self.assertTrue(builder.ingest(lights(5, anchor - 3 * STEP - 1), anchor + 4))
                scene = (
                    builder.build_range("sample")
                    if preset == "range.yaml"
                    else builder.build_window(anchor, "sample")
                )
                times = scene.timestamps_ns.tolist()
                groups = [
                    scene.frame_at(times.index(row)).traffic_lights.group_ids.tolist()
                    for row in (anchor - STEP, anchor)
                ]
                # Every preset includes the 300 ms boundary and drops the older group.
                self.assertEqual(groups, [[3, 4, 5], [1, 2, 3, 4]])

    def test_traffic_lights_per_group(self):
        def lights(stamp_ns, *groups):
            msg = TrafficLightGroupArray(
                traffic_light_groups=[
                    TrafficLightGroup(
                        traffic_light_group_id=group,
                        elements=[TrafficLightElement(color=color, shape=1, status=2)],
                    )
                    for group, color in groups
                ]
            )
            msg.stamp.sec, msg.stamp.nanosec = divmod(stamp_ns, 10**9)
            return msg

        template = (CONFIGS / "range.yaml").read_text()
        per_group = "traffic_lights: {method: previous_per_group, max_age_ns: 300000000}"
        messages = [
            # Publisher A lists groups 1 and 2, publisher B only group 1.
            lights(10 * STEP - 50_000_000, (1, 3), (2, 1)),
            lights(10 * STEP, (1, 0)),  # B: group 1 turns unknown
            lights(13 * STEP, (2, 3)),
            lights(20 * STEP),  # observed, no groups
        ]
        with TemporaryDirectory() as directory:
            config = Path(directory) / "custom.yaml"
            scenes = {}
            for method, rule in (
                ("previous_per_group", per_group),
                ("previous", per_group.replace("previous_per_group", "previous")),
                ("unbounded", "traffic_lights: {method: previous_per_group}"),
            ):
                config.write_text(template.replace(per_group, rule))
                builder = SceneBuilder(config)
                for i in range(25):
                    self.assertTrue(builder.ingest(odometry(i), i * STEP))
                for msg in messages:
                    self.assertTrue(builder.ingest(msg, 0))
                scenes[method] = builder.build_range("sample")
            # Two publishers can stamp their messages alike: disjoint groups all stay,
            # and a repeated group comes from the later arrival.
            config.write_text(template)
            builder = SceneBuilder(config)
            for i in range(25):
                self.assertTrue(builder.ingest(odometry(i), i * STEP))
            for msg in (
                lights(10 * STEP, (1, 3), (2, 1)),
                lights(10 * STEP, (3, 2), (1, 0)),
            ):
                self.assertTrue(builder.ingest(msg, 0))
            same_stamp = builder.build_range("sample")
            for invalid in (
                *(
                    template.replace(
                        f"{key}: {{method: {method},", f"{key}: {{method: previous_per_group,"
                    )
                    for key, method in (
                        ("indicator", "previous"),
                        ("odometry", "interpolate_or_hold_previous"),
                        ("steering", "interpolate_or_hold_previous"),
                    )
                ),
                template.replace(
                    "    method: interpolate_or_hold_previous\n",
                    "    method: previous_per_group\n",
                ),
                template.replace(
                    per_group,
                    "traffic_lights: {method: previous_per_group, max_delta_ns: 200000000}",
                ),
            ):
                self.assertNotEqual(invalid, template)
                config.write_text(invalid)
                with self.assertRaises(ValueError):
                    SceneBuilder(config)

        def row(scene, index):
            value = scene.frame_at(index).traffic_lights
            if value is None:
                return None
            return (
                value.timestamp_ns,
                value.group_ids.tolist(),
                value.element_colors.tolist(),
                value.element_timestamps_ns.tolist(),
            )

        scene = scenes["previous_per_group"]
        early = 10 * STEP - 50_000_000
        self.assertIsNone(row(scene, 9))
        # Group 1 comes from B's newer message, unknown included; group 2 from A's.
        self.assertEqual(row(scene, 10), (10 * STEP, [1, 2], [0, 1], [10 * STEP, early]))
        self.assertEqual(row(scene, 11), (10 * STEP, [1, 2], [0, 1], [10 * STEP, early]))
        self.assertEqual(row(scene, 12), (10 * STEP, [1, 2], [0, 1], [10 * STEP, early]))
        self.assertEqual(row(scene, 13), (13 * STEP, [2, 1], [3, 0], [13 * STEP, 10 * STEP]))
        self.assertEqual(row(scene, 16), (13 * STEP, [2], [3], [13 * STEP]))
        self.assertIsNone(row(scene, 17))
        empty = scene.frame_at(20).traffic_lights
        self.assertEqual((empty.timestamp_ns, len(empty.group_ids)), (20 * STEP, 0))
        # An empty update advances the batch time and preserves held groups.
        self.assertEqual(
            row(scenes["unbounded"], 20),
            (20 * STEP, [2, 1], [3, 0], [13 * STEP, 10 * STEP]),
        )
        scene.validate()
        self.assertEqual(row(same_stamp, 10), (10 * STEP, [3, 1, 2], [2, 0, 1], [10 * STEP] * 3))
        same_stamp.validate()
        # previous keeps one message, so group 2 is lost at row 10.
        self.assertEqual(row(scenes["previous"], 10), (10 * STEP, [1], [0], [10 * STEP]))

    def test_tracking_freshness_is_one_second_in_every_preset(self):
        for preset in ("online.yaml", "window.yaml", "range.yaml"):
            with self.subTest(preset=preset):
                builder = SceneBuilder(CONFIGS / preset)
                self.assertTrue(builder.ingest(odometry(0), 0))
                objects = TrackedObjects()
                objects.header.frame_id = "map"
                self.assertTrue(builder.ingest(objects, 0))
                for i in (10, 11):
                    self.assertTrue(builder.ingest(odometry(i), i * STEP))
                if preset == "range.yaml":
                    fresh = builder.build_range("fresh", start_ns=10 * STEP).current_frame
                    expired = builder.build_range("expired", start_ns=11 * STEP).current_frame
                else:
                    fresh = builder.build_window(10 * STEP, "fresh").current_frame
                    expired = builder.build_window(11 * STEP, "expired").current_frame
                self.assertIsNotNone(fresh.annotations)
                self.assertIsNone(expired.annotations)

    def test_training_window_centers(self):
        builder = SceneBuilder(CONFIGS / "window.yaml")
        for i in (0, 1, 4, 7):
            builder.ingest(odometry(i), i * STEP)
        self.assertEqual(builder.window_anchors(2 * STEP), [0, STEP, 4 * STEP])
        from t4scene import SceneMetadata

        meta = SceneMetadata(
            "train",
            recording_id="bag-1",
            object_annotation_source="auto_label",
        )
        scene = builder.build_window(STEP, meta)
        self.assertEqual(scene.scene_metadata, meta)
        self.assertEqual((len(scene.timestamps_ns), scene.current_index), (117, 36))
        scene.validate()

    def test_bad_observations_do_not_replace_valid_route(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        self.assertTrue(builder.ingest(odometry(0), 0))
        lane = LaneletPrimitive(id=42, primitive_type="lane")
        route = LaneletRoute(segments=[LaneletSegment(preferred_primitive=lane, primitives=[lane])])
        route.header.frame_id = "map"
        route.goal_pose.orientation.w = 1.0
        self.assertTrue(builder.ingest(route, 0))

        route.header.stamp.nanosec = STEP
        route.segments[0].primitives[0].primitive_type = "unsupported"
        self.assertFalse(builder.ingest(route, STEP))
        with self.assertRaisesRegex(ValueError, "unsupported route primitive"):
            builder.convert(route)

        obj = TrackedObject()
        obj.shape.type = 9
        objects = TrackedObjects(objects=[obj])
        objects.header.frame_id = "map"
        self.assertFalse(builder.ingest(objects, STEP))
        self.assertTrue(builder.ingest(odometry(2), 2 * STEP))
        scene = builder.build_latest_window("valid")
        self.assertEqual(scene.current_frame.route.segments[0].preferred_lane_id, 42)
        self.assertIsNone(scene.current_frame.annotations)

    def test_route_with_legacy_lanes_and_an_area_segment(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        primitives = [
            LaneletPrimitive(id=11),
            LaneletPrimitive(id=22, primitive_type="area"),
            LaneletPrimitive(id=33, primitive_type="lane"),
        ]
        route = LaneletRoute(
            segments=[LaneletSegment(preferred_primitive=p, primitives=[p]) for p in primitives]
        )
        route.header.frame_id = "map"
        route.goal_pose.orientation.w = 1.0
        route.goal_pose.position.x = 57.0
        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(route, 0))
        frame = builder.build_latest_window("mixed-route").current_frame
        self.assertEqual([s.preferred_lane_id for s in frame.route.segments], [11, 33])
        self.assertEqual(frame.goal_pose_3d[0, 3], 57.0)

    def test_pruning_preserves_routes_at_different_receipt_cutoffs(self):
        builder = SceneBuilder(CONFIGS / "window.yaml")
        for measured, received, lane_id in ((1, 1, 11), (2, 11, 22), (2, 12, 33)):
            lane = LaneletPrimitive(id=lane_id, primitive_type="lane")
            route = LaneletRoute(
                segments=[LaneletSegment(preferred_primitive=lane, primitives=[lane])]
            )
            route.header.frame_id = "map"
            route.header.stamp = odometry(measured).header.stamp
            route.goal_pose.orientation.w = 1.0
            self.assertTrue(builder.ingest(route, received * STEP))
        self.assertTrue(builder.ingest(odometry(10), 10 * STEP))
        builder.discard_before(9 * STEP)
        for cutoff, expected in ((10, 11), (11, 22), (12, 33)):
            with self.subTest(cutoff=cutoff):
                scene = builder.build_window(10 * STEP, "replay", received_through_ns=cutoff * STEP)
                self.assertEqual(scene.current_frame.route.segments[0].preferred_lane_id, expected)

    def test_first_persistent_route_can_arrive_after_pruning(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        anchor, received = 100 * STEP, 101 * STEP
        self.assertTrue(builder.ingest(odometry(100), anchor))
        builder.discard_before(60 * STEP)

        lane = LaneletPrimitive(id=42, primitive_type="lane")
        route = LaneletRoute(segments=[LaneletSegment(preferred_primitive=lane, primitives=[lane])])
        route.header.frame_id = "map"
        route.header.stamp.sec = 1
        route.goal_pose.orientation.w = 1.0
        route.goal_pose.position.x = 57.0
        self.assertTrue(builder.ingest(route, received))
        route.goal_pose.position.x = 58.0
        self.assertTrue(builder.ingest(route, received + STEP))

        before_receipt = builder.build_window(anchor, "before", received_through_ns=received - 1)
        self.assertIsNone(before_receipt.current_frame.route)
        self.assertIsNone(before_receipt.current_frame.goal_pose_3d)
        after_receipt = builder.build_window(anchor, "after", received_through_ns=received)
        self.assertEqual(after_receipt.current_frame.route.segments[0].preferred_lane_id, 42)
        self.assertEqual(after_receipt.current_frame.goal_pose_3d[0, 3], 57.0)
        restored = builder.build_window(anchor, "restored", received_through_ns=received + STEP)
        self.assertEqual(restored.current_frame.goal_pose_3d[0, 3], 58.0)

    def test_object_orientation_uses_the_reported_quaternion(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        obj = TrackedObject()
        k = obj.kinematics
        q = k.pose_with_covariance.pose.orientation
        q.z = 1.0
        q.w = 0.0
        k.twist_with_covariance.twist.linear.x = 5.0
        k.acceleration_with_covariance.accel.linear.x = 2.0
        obj.shape.dimensions.x = 4.0
        msg = TrackedObjects(objects=[obj])
        msg.header.frame_id = "map"

        for availability in (k.UNAVAILABLE, k.SIGN_UNKNOWN, k.AVAILABLE, 255):
            k.orientation_availability = availability
            boxes = builder.convert(msg).current_frame.annotations.boxes
            self.assertEqual(boxes.orientations.tolist(), [[0.0, 0.0, 1.0, 0.0]])
            self.assertAlmostEqual(float(boxes.velocities[0, 0]), -5.0)
            self.assertAlmostEqual(float(boxes.accelerations[0, 0]), -2.0)

        for invalid_z in (0.0, float("nan"), 2.0):
            q.z = invalid_z
            boxes = builder.convert(msg).current_frame.annotations.boxes
            self.assertEqual(float(boxes.dimensions[0, 1]), 4.0)
            for field in (
                boxes.headings,
                boxes.orientations,
                boxes.velocities,
                boxes.accelerations,
            ):
                self.assertTrue(field.mask.all())

    def test_classification_uses_finite_scores_and_preserves_objects(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        car = ObjectClassification.CAR
        pedestrian = ObjectClassification.PEDESTRIAN
        scores = [
            [(pedestrian, float("nan")), (car, 0.8), (pedestrian, 0.8)],
            [(car, float("inf")), (pedestrian, 0.0)],
            [(255, 0.8), (car, 0.4)],
            [(255, 0.0), (car, 0.4)],
            [],
            [(ObjectClassification.UNKNOWN, 1.0)],
        ]
        objects = []
        for index, classifications in enumerate(scores):
            obj = TrackedObject(
                classification=[
                    ObjectClassification(label=label, probability=score)
                    for label, score in classifications
                ]
            )
            obj.object_id.uuid[0] = index
            objects.append(obj)
        msg = TrackedObjects(objects=objects)
        msg.header.frame_id = "map"
        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(msg, 0))
        for scene, outputs in (
            builder.convert_with_outputs(msg, "categories", include_annotations=False),
            builder.build_latest_window_with_outputs("categories", include_annotations=False),
        ):
            frame = scene.current_frame
            self.assertIsNone(scene.annotations)
            self.assertEqual(len(outputs.outputs), 1)
            self.assertIsNone(frame.annotations)
            self.assertEqual(
                outputs.outputs[0].boxes.objects.labels.tolist(), [2, 7, 0, 2, None, 0]
            )
            self.assertAlmostEqual(outputs.outputs[0].boxes.label_probabilities[0], 0.8)
            self.assertTrue(np.ma.is_masked(outputs.outputs[0].boxes.label_probabilities[2]))

    def test_nonfinite_motion_masks_only_the_affected_object_field(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        objects = [TrackedObject() for _ in range(3)]
        for index, obj in enumerate(objects):
            obj.object_id.uuid[0] = index
            obj.shape.dimensions.x = 4.0
            obj.kinematics.pose_with_covariance.pose.position.x = float(index)
            obj.kinematics.pose_with_covariance.pose.orientation.w = 1.0
            obj.kinematics.twist_with_covariance.twist.linear.x = 5.0
            obj.kinematics.acceleration_with_covariance.accel.linear.x = 2.0
        objects[1].kinematics.twist_with_covariance.twist.linear.x = float("nan")
        objects[2].kinematics.acceleration_with_covariance.accel.linear.x = float("inf")
        msg = TrackedObjects(objects=objects)
        msg.header.frame_id = "map"

        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(msg, 0))
        for scene in (builder.convert(msg), builder.build_latest_window("partial-motion")):
            boxes = scene.current_frame.annotations.boxes
            self.assertEqual(boxes.positions[:, 0].tolist(), [0.0, 1.0, 2.0])
            self.assertEqual(boxes.dimensions[:, 1].tolist(), [4.0] * 3)
            self.assertEqual(boxes.orientations.tolist(), [[0.0, 0.0, 0.0, 1.0]] * 3)
            self.assertEqual(boxes.velocities.tolist(), [[5.0, 0.0], [None, None], [5.0, 0.0]])
            self.assertEqual(boxes.accelerations.tolist(), [[2.0, 0.0], [2.0, 0.0], [None, None]])

    def test_cylinder_dimensions_follow_box_column_order(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        obj = TrackedObject()
        obj.shape.type = obj.shape.CYLINDER
        obj.shape.dimensions.x = 0.6
        obj.shape.dimensions.y = 0.9
        obj.shape.dimensions.z = 1.8
        msg = TrackedObjects(objects=[obj])
        msg.header.frame_id = "map"

        self.assertTrue(builder.ingest(odometry(0), 0))
        self.assertTrue(builder.ingest(msg, 0))
        for scene in (builder.convert(msg), builder.build_latest_window("cylinder")):
            cylinder = scene.current_frame.annotations.cylinders
            self.assertEqual(cylinder.dimensions.tolist(), [[0.9, 0.6, 1.8]])

    def test_cylinders_keep_each_known_dimension_and_their_identity(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        nan = float("nan")
        inf = float("inf")
        dimensions = [(nan, 0.9, 1.8), (0.6, inf, 1.8), (0.6, 0.9, nan), (nan, inf, -inf)]
        objects = []
        for index, (length, width, height) in enumerate(dimensions):
            obj = TrackedObject()
            obj.object_id.uuid[-1] = index + 1
            obj.kinematics.pose_with_covariance.pose.position.x = float(index)
            obj.kinematics.pose_with_covariance.pose.orientation.w = 1.0
            obj.shape.type = obj.shape.CYLINDER
            obj.shape.dimensions.x = length
            obj.shape.dimensions.y = width
            obj.shape.dimensions.z = height
            objects.append(obj)
        msg = TrackedObjects(objects=objects)
        msg.header.frame_id = "map"

        self.assertTrue(builder.ingest(odometry(0), 0))
        converted = builder.convert(msg)
        self.assertTrue(builder.ingest(msg, 0))
        for scene in (converted, builder.build_latest_window("cylinder-masks")):
            cylinder = scene.current_frame.annotations.cylinders
            self.assertEqual(
                cylinder.dimensions.tolist(),
                [[0.9, None, 1.8], [None, 0.6, 1.8], [0.9, 0.6, None], [None, None, None]],
            )
            self.assertEqual(cylinder.positions[:, 0].tolist(), [0.0, 1.0, 2.0, 3.0])
            self.assertEqual(cylinder.headings.tolist(), [0.0] * 4)
            self.assertEqual(
                list(cylinder.track_ids),
                [f"00000000-0000-0000-0000-{index + 1:012x}" for index in range(4)],
            )

    def test_nonfinite_tracked_object_geometry_still_rejects_invalid_required_fields(self):
        builder = SceneBuilder(CONFIGS / "online.yaml")
        for field, kind in (
            ("length", TrackedObject().shape.BOUNDING_BOX),
            ("height", TrackedObject().shape.POLYGON),
            ("position", TrackedObject().shape.CYLINDER),
        ):
            with self.subTest(field=field):
                obj = TrackedObject()
                obj.shape.type = kind
                if field == "length":
                    obj.shape.dimensions.x = float("nan")
                elif field == "height":
                    obj.shape.dimensions.z = float("nan")
                else:
                    obj.kinematics.pose_with_covariance.pose.position.x = float("nan")
                msg = TrackedObjects(objects=[obj])
                msg.header.frame_id = "map"
                with self.assertRaisesRegex(ValueError, "nonfinite tracked object"):
                    builder.convert(msg)

    def test_polygon_footprints_across_presets(self):
        from geometry_msgs.msg import Point32
        from t4scene import T4Scene

        obj = TrackedObject()
        obj.kinematics.orientation_availability = obj.kinematics.AVAILABLE
        pose = obj.kinematics.pose_with_covariance.pose
        pose.orientation.w = 1.0
        pose.position.x = 5.0
        obj.shape.type = obj.shape.POLYGON
        obj.shape.dimensions.x = float("nan")
        obj.shape.dimensions.y = float("nan")
        obj.shape.dimensions.z = 2.0
        obj.shape.footprint.points = [
            Point32(x=0.0, y=0.0),
            Point32(x=1.0, y=0.0),
            Point32(x=0.0, y=1.0),
        ]
        msg = TrackedObjects(objects=[obj])
        msg.header.frame_id = "map"

        for name in ("online.yaml", "window.yaml", "range.yaml"):
            builder = SceneBuilder(CONFIGS / name)
            self.assertTrue(builder.ingest(odometry(0), 0))
            self.assertTrue(builder.ingest(msg, 0))
            if name == "range.yaml":
                built = builder.build_range("polygon")
            else:
                built = builder.build_latest_window("polygon")
            for scene in (builder.convert(msg), built):
                with self.subTest(config=name, rows=len(scene.timestamps_ns)):
                    restored = T4Scene.from_proto(scene.to_proto())
                    polygon = restored.current_frame.annotations.polygons
                    self.assertEqual(polygon.positions.tolist(), [[5.0, 0.0, 0.0]])
                    self.assertEqual(polygon.heights.tolist(), [2.0])
                    self.assertEqual(len(polygon.track_ids), 1)
                    self.assertEqual(polygon.footprint_available.tolist(), [True])
                    self.assertEqual(
                        polygon.vertices.tolist(), [[5.0, 0.0], [6.0, 0.0], [5.0, 1.0]]
                    )

    def test_nearly_edge_on_footprint_can_be_serialized(self):
        from geometry_msgs.msg import Point32
        from t4scene import T4Scene

        obj = TrackedObject()
        pose = obj.kinematics.pose_with_covariance.pose
        orientation = pose.orientation
        orientation.x = 0.4427701267914858
        orientation.y = 0.5513207912105726
        orientation.z = 0.5513207912105723
        orientation.w = 0.4427701267914856
        obj.shape.type = obj.shape.POLYGON
        obj.shape.dimensions.z = 1.0
        obj.shape.footprint.points = [
            Point32(x=0.0, y=0.0),
            Point32(x=0.3547491315895899, y=0.0),
            Point32(x=2.841233820733091, y=1.6316352202717053),
        ]
        msg = TrackedObjects(objects=[obj])
        msg.header.frame_id = "map"

        builder = SceneBuilder(CONFIGS / "window.yaml")
        for x, y in ((0.0, 0.0), (100.1, 120.2), (1000.1, 1200.2), (500000.1, 5700000.2)):
            with self.subTest(position=(x, y)):
                pose.position.x, pose.position.y = x, y
                restored = T4Scene.from_proto(builder.convert(msg).to_proto())
                polygon = restored.current_frame.annotations.polygons
                self.assertEqual(polygon.positions.tolist(), [[x, y, 0.0]])
                self.assertEqual(polygon.footprint_available.tolist(), [False])
                self.assertEqual(polygon.vertices.shape, (0, 2))

    def test_recording_without_steering(self):
        with TemporaryDirectory() as directory:
            bag = Path(directory) / "recording"
            writer = rosbag2_py.SequentialWriter()
            writer.open(
                rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("", ""),
            )
            topic = "/localization/kinematic_state"
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=topic,
                    type="nav_msgs/msg/Odometry",
                    serialization_format="cdr",
                    **TOPIC_METADATA_ID,
                )
            )
            writer.write(topic, serialize_message(odometry(0)), 0)
            bad_motion = odometry(1)
            bad_motion.header.frame_id = "unexpected_frame"
            writer.write(topic, serialize_message(bad_motion), STEP)
            writer.write(topic, b"\x00", STEP + 1)
            writer.write(topic, serialize_message(odometry(2)), 2 * STEP)
            del writer  # Humble closes the recording on writer destruction.
            builder = SceneBuilder.open_bag(bag, CONFIGS / "range.yaml")
            scene = builder.build_range("drive")
            self.assertEqual(scene.timestamps_ns.tolist(), [0, STEP, 2 * STEP])
            self.assertEqual(float(scene.ego.poses_3d[1, 0, 3]), 1.0)
            self.assertIsNone(scene.current_frame.ego_status.tire_steering_angle)
            section = builder.build_range("section", start_ns=STEP, end_ns=2 * STEP + 1)
            self.assertEqual(section.timestamps_ns.tolist(), [2 * STEP])
            self.assertEqual(
                builder.build_range("tail", start_ns=1).timestamps_ns.tolist(), [2 * STEP]
            )
            self.assertEqual(
                builder.build_range("head", end_ns=2 * STEP).timestamps_ns.tolist(), [0, STEP]
            )
            with self.assertRaises(ValueError):
                builder.build_range("empty", start_ns=STEP, end_ns=STEP)

    def test_standard_zstd_rosbags(self):
        with TemporaryDirectory() as directory:
            work = Path(directory)
            raw = work / "raw"
            writer = rosbag2_py.SequentialWriter()
            writer.open(
                rosbag2_py.StorageOptions(uri=str(raw), storage_id="sqlite3"),
                rosbag2_py.ConverterOptions("", ""),
            )
            topic = "/localization/kinematic_state"
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=topic,
                    type="nav_msgs/msg/Odometry",
                    serialization_format="cdr",
                    **TOPIC_METADATA_ID,
                )
            )
            writer.write(topic, serialize_message(odometry(0)), 0)
            writer.write(topic, serialize_message(odometry(1)), STEP)
            del writer

            for mode in ("FILE", "MESSAGE"):
                with self.subTest(mode=mode):
                    compressed = work / mode.lower()
                    options = work / "convert.yaml"
                    options.write_text(
                        "output_bags:\n"
                        f"- uri: {compressed}\n"
                        "  storage_id: sqlite3\n"
                        "  all: true\n"
                        f"  compression_mode: {mode}\n"
                        "  compression_format: zstd\n"
                    )
                    subprocess.run(
                        ["ros2", "bag", "convert", "-i", str(raw), "-o", str(options)],
                        check=True,
                        capture_output=True,
                    )
                    original = {p.name: p.read_bytes() for p in compressed.iterdir()}
                    builder = SceneBuilder.open_bag(compressed, CONFIGS / "range.yaml")
                    scene = builder.build_range("compressed")
                    self.assertEqual(scene.timestamps_ns.tolist(), [0, STEP])
                    self.assertEqual(scene.frame_at(1).ego_status.ego_pose_3d[0, 3], 1.0)
                    self.assertEqual(
                        {p.name: p.read_bytes() for p in compressed.iterdir()}, original
                    )


if __name__ == "__main__":
    unittest.main()
