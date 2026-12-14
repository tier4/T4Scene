"""Python and an installed C++ consumer exchange the same physical data contract."""

import os
import subprocess
from pathlib import Path
from dataclasses import replace


import numpy as np
import pytest

from t4scene import PlanningOutputMetadata, PerceptionOutputMetadata, OutputProducer, T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapReference
from t4scene.data.objects import BoxObjects, CylinderObjects, Objects
from t4scene import PerceptionOutputs, PlanningOutputs, PlanningOutput
from t4scene.data.perception import Detections, PerceptionOutput
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.ego import EgoShape
from t4scene.protobuf import common_pb2, planning_output_pb2, perception_output_pb2
from t4scene.protobuf import t4_scene_pb2 as pb
from t4scene.requirements import SceneRequirements


@pytest.fixture
def cpp_exchange():
    path = os.environ.get("T4SCENE_CPP_EXCHANGE")
    if not path:
        pytest.skip(
            "set T4SCENE_CPP_EXCHANGE to the installed-consumer executable; required in C++ CI"
        )
    executable = Path(path)
    assert executable.is_file(), f"missing C++ consumer: {executable}"
    return str(executable.resolve())


@pytest.fixture
def rich_scene(packed_scene):
    scene = packed_scene
    scene.ego.shape = EgoShape(4.0, 2.0, 2.8, 3.0, 0.8)
    scene.ego.available = np.ones(5, dtype=bool)
    for name in ["velocities_3d", "accelerations_3d", "angular_velocities_3d"]:
        setattr(scene.ego, name, np.ma.array(np.ones((5, 3)), mask=False))
    for name in ["tire_steering_angles", "steering_wheel_angles"]:
        setattr(scene.ego, name, np.linspace(0, 0.2, 5))
    scene.ego.turn_indicators = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    for name in [
        "odometry_timestamps_ns",
        "acceleration_timestamps_ns",
        "tire_steering_timestamps_ns",
        "steering_wheel_timestamps_ns",
        "turn_indicator_timestamps_ns",
    ]:
        setattr(scene.ego, name, scene.timestamps_ns.copy())
    scene.global_origin_3d = np.eye(4)
    scene.global_origin_3d[:3, 3] = (1.0, 2.0, 3.0)
    goal = np.eye(4)
    goal[:2, 3] = (1.0, 2.0)
    scene.goal_poses_3d = np.ma.array(np.repeat(goal[None], 5, axis=0), mask=False)
    scene.goal_poses_3d.mask[1] = True
    start = np.eye(4)
    start[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    start[:3, 3] = (-5.0, 4.0, 0.5)
    scene.start_poses_3d = np.ma.array(np.repeat(start[None], 5, axis=0), mask=False)
    scene.start_poses_3d.mask[3] = True
    # Elongated along x and correlated with y: changes under a rotation of the frame.
    covariance = np.array([[0.09, 0.02, 0.0], [0.02, 0.04, 0.0], [0.0, 0.0, 0.25]])
    scene.ego.position_covariances_3d = np.ma.array(
        np.repeat(covariance[None], 5, axis=0), mask=False
    )
    scene.ego.position_covariances_3d.mask[2] = True
    scene.scene_metadata.object_annotation_source = "simulator"
    scene.annotations.source_label_names = {42: "pedestrian.child"}
    boxes = scene.annotations.values.boxes
    boxes.source_label = np.ma.array(
        np.full(len(boxes), 42, dtype=np.int16), mask=np.arange(len(boxes)) != 0
    )
    scene.scene_metadata.vehicle_id = "vehicle-7"
    scene.map = MapReference(
        sha256="a" * 64,
        map_id="",
        global_origin=np.array([0.0, 0.0, 0.0]),
        global_origin_3d=np.eye(4),
        scope="local",
        has_elevation=False,
    )
    route = RouteData([RouteSegment(np.array([42, 43]), 42)], timestamp_ns=1)
    scene.routes = RouteSequence.from_samples([route, None, route, RouteData([]), route])
    cam = Camera(
        "front",
        image=np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        camera2ego_rotation=np.eye(3),
        camera2ego_translation=np.zeros(3),
        intrinsics=np.eye(3),
        distortion=np.zeros(5),
        timestamp_ns=7,
    )
    scene.cameras = [Cameras({"front": cam}), None, Cameras({}), Cameras({"front": cam}), None]
    scene.lidar = [
        Lidar(lidar_pc=np.zeros((2, 5), dtype=np.float32), timestamp_ns=9),
        None,
        Lidar(lidar_pc=np.zeros((0, 5), dtype=np.float32)),
        None,
        None,
    ]
    # Exercise the remaining group and all nullable common object columns.
    b = scene.annotations.values.boxes
    n = len(b.positions)
    b.headings = np.zeros(n)
    b.orientations = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    b.velocities = np.zeros((n, 2))
    b.accelerations = np.zeros((n, 2))
    b.labels = np.zeros(n, dtype=np.int64)
    b.dimensions = np.ones((n, 3))
    scene.annotations.values.cylinders = CylinderObjects(
        positions=np.zeros((1, 3)),
        dimensions=np.ma.array([[2.5, 2.0, 3.0]], mask=[[False, False, True]]),
        track_ids=[None],
    )
    scene.annotations.cylinder_offsets = np.array([0, 1, 1, 1, 1, 1])
    v = scene.traffic_lights.values
    e = len(v.element_colors)
    v.element_shapes = np.zeros(e, dtype=np.int64)
    v.element_statuses = np.ones(e, dtype=np.int64)
    v.element_confidences = np.ones(e)
    v.element_timestamps_ns = np.arange(e, dtype=np.int64)
    scene.model_data = {
        "text": "hello",
        "scalar": np.array(3.0),
        "masked": np.ma.array([3.0, 4.0], mask=[0, 1]),
        "empty": np.ma.array(np.zeros((0, 2), np.float32), mask=False),
    }
    for dtype in [
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
    ]:
        scene.model_data[np.dtype(dtype).name] = np.array([0, 1], dtype=dtype)
    scene.model_data["uint64"] = np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64)
    scene.validate()
    return scene


def test_consumer_requirements_match_on_the_same_scene(cpp_exchange, rich_scene, tmp_path):
    required = {
        "ego",
        "annotations",
        "map",
        "route",
        "traffic_lights",
        "cameras",
        "lidar",
        "goal",
        "model_data",
    }
    req = SceneRequirements(fields=required)
    source = tmp_path / "coverage.pb"

    def check_cpp():
        source.write_bytes(rich_scene.to_proto().SerializeToString())
        return subprocess.run(
            [cpp_exchange, str(source), "--require", *sorted(required)],
            capture_output=True,
            text=True,
        )

    req.validate(rich_scene)
    check_cpp().check_returncode()

    rich_scene.goal_poses_3d = rich_scene.routes = None
    with pytest.raises(ValueError, match="missing Scene fields: goal, route") as error:
        req.validate(rich_scene)
    result = check_cpp()
    assert result.returncode != 0
    assert result.stderr.strip() == str(error.value)


def test_all_components_and_numeric_types_roundtrip(cpp_exchange, rich_scene, tmp_path):
    wire = rich_scene.to_proto()
    source, output = tmp_path / "input.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, str(source), str(output)], check=True)
    actual = pb.T4Scene.FromString(output.read_bytes())
    assert actual == wire
    restored = T4Scene.from_proto(actual)
    restored.validate()


@pytest.mark.parametrize(("start", "stop"), [(0, 4), (1, 4)])
def test_packed_time_slice_matches_python(cpp_exchange, rich_scene, tmp_path, start, stop):
    source, output = tmp_path / "input.pb", tmp_path / "slice.pb"
    source.write_bytes(rich_scene.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, str(source), str(output), str(start), str(stop)], check=True)
    expected = rich_scene.slice_time(start, stop, slice_model_data=lambda *args: None).to_proto()
    actual = pb.T4Scene.FromString(output.read_bytes())
    assert actual == expected
    T4Scene.from_proto(actual).validate()


def test_native_construction_and_independent_edit_decode_in_python(cpp_exchange, tmp_path):
    output = tmp_path / "native.pb"
    subprocess.run([cpp_exchange, "--make", str(output)], check=True)
    scene = T4Scene.from_proto(pb.T4Scene.FromString(output.read_bytes()))
    assert scene.scene_metadata.scene_id == "native-computation"
    np.testing.assert_array_equal(scene.timestamps_ns, [100, 200])
    assert scene.ego.velocities_3d[1, 0] == 40
    assert np.ma.getmaskarray(scene.ego.velocities_3d)[0, 2]
    np.testing.assert_array_equal(scene.model_data["features"], [[1, 2]])


@pytest.mark.parametrize(
    "invalid", ["missing_time", "bytes", "masked_offsets", "route_index", "dtype"]
)
def test_invalid_wire_is_rejected(cpp_exchange, rich_scene, tmp_path, invalid):
    wire = rich_scene.to_proto()
    if invalid == "missing_time":
        wire.ClearField("timestamps_ns")
    elif invalid == "bytes":
        wire.timestamps_ns.data = b"x"
    elif invalid == "masked_offsets":
        wire.annotations.box_offsets.mask = b"\1" * 6
    elif invalid == "route_index":
        wire.routes.indices.data = b"\x7f" * 40
    elif invalid == "dtype":
        wire.ego.poses_3d.dtype = common_pb2.NumericArray.FLOAT32
    source, output = tmp_path / "invalid.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run([cpp_exchange, str(source), str(output)], capture_output=True)
    assert result.returncode != 0
    assert result.stderr
    assert not output.exists()


def test_reanchor_matches_python(cpp_exchange, rich_scene, tmp_path):
    from t4scene.data.map import map_to_scene

    rich_scene.ego.velocities_3d.mask[0, 1] = True
    rich_scene.ego.position_covariances_3d[0, 0, 1] += 5e-10
    poses = np.ma.array(
        rich_scene.ego.poses_3d, mask=np.ma.getmaskarray(rich_scene.ego.poses_3d).copy()
    )
    poses.mask[0, 3, 3] = True
    poses.mask[1, 3, 0] = True
    rich_scene.ego.poses_3d = poses
    origin = (3, -4, 0.7)
    source, output = tmp_path / "input.pb", tmp_path / "anchored.pb"
    source.write_bytes(rich_scene.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, str(source), str(output), *map(str, origin)], check=True)
    actual = T4Scene.from_proto(pb.T4Scene.FromString(output.read_bytes()))
    expected = rich_scene.reanchor(origin, reanchor_model_data=lambda _, m: {"old_to_new": m})
    expected.validate()
    covariances = actual.ego.position_covariances_3d
    np.testing.assert_array_equal(
        covariances.compressed(), covariances.swapaxes(-1, -2).compressed()
    )
    pose_mask = np.ma.getmaskarray(actual.ego.poses_3d)
    assert not pose_mask[:2, :3, :].any()
    np.testing.assert_array_equal(pose_mask[:2, 3, :], poses.mask[:2, 3, :])
    for a, b in [
        (actual.ego.poses_3d, expected.ego.poses_3d),
        (actual.ego.velocities_3d, expected.ego.velocities_3d),
        (actual.goal_poses_3d, expected.goal_poses_3d),
        (actual.start_poses_3d, expected.start_poses_3d),
        (actual.ego.position_covariances_3d, expected.ego.position_covariances_3d),
        (
            actual.annotations.values.polygons.vertices,
            expected.annotations.values.polygons.vertices,
        ),
        (
            actual.annotations.values.boxes.orientations,
            expected.annotations.values.boxes.orientations,
        ),
        (map_to_scene(actual), map_to_scene(expected)),
        (actual.model_data["old_to_new"], expected.model_data["old_to_new"]),
    ]:
        np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
        np.testing.assert_allclose(np.ma.compressed(a), np.ma.compressed(b), atol=1e-12)


@pytest.mark.parametrize("row", [1, 3])
def test_single_row_route_table(cpp_exchange, rich_scene, tmp_path, row):
    rich_scene.current_index = row
    source, output = tmp_path / "in", tmp_path / "out"
    source.write_bytes(rich_scene.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, source, output, str(row), str(row + 1)], check=True)
    expected = rich_scene.slice_time(row, row + 1, slice_model_data=lambda *_: None)
    assert pb.T4Scene.FromString(output.read_bytes()) == expected.to_proto()


@pytest.mark.parametrize(
    "case",
    [
        "scale",
        "map-planar",
        "goal",
        "route-start",
        "ego",
        "covariance-asymmetric",
        "covariance-negative",
        "covariance-partial",
        "indicator",
        "color",
        "shape",
        "status",
        "confidence",
        "signal-columns",
        "label",
        "quaternion",
        "track-id",
        "polygon",
        "annotation-source",
        "source-label-index",
        "source-label-names",
        "source-label-ownership",
    ],
)
def test_both_decoders_reject_invalid_values(cpp_exchange, rich_scene, tmp_path, case):
    scene = rich_scene
    signals = scene.traffic_lights.values
    boxes = scene.annotations.values.boxes
    if case == "scale":
        scene.global_origin_3d[0, 0] = 2
    elif case == "goal":
        scene.goal_poses_3d = np.tile(np.diag([-1.0, 1.0, 1.0, 1.0]), (5, 1, 1))
    elif case == "route-start":
        scene.start_poses_3d = np.tile(np.diag([-1.0, 1.0, 1.0, 1.0]), (5, 1, 1))
    elif case == "ego":
        scene.ego.poses_3d[0, 0, 0] = 2
    elif case == "covariance-asymmetric":
        scene.ego.position_covariances_3d[0, 0, 1] = 0.5
    elif case == "covariance-negative":
        scene.ego.position_covariances_3d[0] = np.diag([0.1, -0.1, 0.1])
    elif case == "covariance-partial":
        scene.ego.position_covariances_3d[0, 2, 2] = np.ma.masked
    elif case == "indicator":
        scene.ego.turn_indicators[0] = -1
    elif case in ("color", "shape", "status", "confidence"):
        field = {
            "color": "element_colors",
            "shape": "element_shapes",
            "status": "element_statuses",
            "confidence": "element_confidences",
        }[case]
        getattr(signals, field)[0] = 99
    elif case == "signal-columns":
        from t4scene.data.traffic_light import TrafficLights

        scene.traffic_lights.values = TrafficLights()
        scene.traffic_lights.group_offsets = np.zeros(6, dtype=np.int64)
    elif case == "source-label-index":
        boxes.source_label[0] = 7
    elif case == "source-label-names":
        scene.annotations.source_label_names = {42: ""}
    elif case == "source-label-ownership":
        scene.annotations.values.source_label_names = {42: "ambiguous"}
    elif case == "label":
        boxes.labels[0] = 99
    elif case == "quaternion":
        boxes.orientations[0, 3] = 2
    elif case == "track-id":
        scene.annotations.values.cylinders.track_ids = [boxes.track_ids[0]]
    elif case == "polygon":
        points = scene.annotations.values.polygons.vertices
        points[[0, 1]] = points[[1, 0]]
    wire = scene.to_proto(validate=False)
    if case == "map-planar":
        wire.map.global_origin.cos_yaw = 0
    if case == "annotation-source":
        wire.scene_metadata.object_annotation_source = 99
    with pytest.raises(ValueError):
        T4Scene.from_proto(wire)
    source = tmp_path / "invalid.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run([cpp_exchange, source, tmp_path / "out"], capture_output=True)
    assert result.returncode != 0, case


# Each SDK must give the other's answer close to the limit of the covariance rule: its
# tolerance is 1e-9 * (1 + trace), on the smallest eigenvalue.
_NEARLY_SINGULAR = np.full((3, 3), -0.5000000004) + 1.5000000004 * np.eye(3)  # -8e-10
_SLIGHTLY_INDEFINITE = np.array([[0.0, 1e-5, 0.0], [1e-5, 0.0, 0.0], [0.0, 0.0, 1.0]])  # -1e-5


@pytest.mark.parametrize(
    ("covariance", "valid"),
    [
        (_NEARLY_SINGULAR, True),
        (_SLIGHTLY_INDEFINITE, False),
        (np.diag([1e-12, 1e-12, 1e6]), True),
        (np.diag([-0.5, 0.04, 1e6]), False),
        (np.diag([1.0, 1.0, -1e-8]), False),
        # Mirrored entries 2e-9 and 3e-9 apart: norms of 3.5e-9 and 5.2e-9 around 4e-9.
        (np.eye(3) + 2e-9 * np.triu(np.ones((3, 3)), 1), True),
        (np.eye(3) + 3e-9 * np.triu(np.ones((3, 3)), 1), False),
    ],
)
def test_both_sdks_apply_one_covariance_rule(cpp_exchange, rich_scene, tmp_path, covariance, valid):
    rich_scene.ego.position_covariances_3d[0] = covariance
    wire = rich_scene.to_proto(validate=False)
    source = tmp_path / "in"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run([cpp_exchange, source, tmp_path / "out"], capture_output=True)
    if valid:
        T4Scene.from_proto(wire)
        # The rule holds in any Scene axes, so a reanchored window stays readable.
        turned = T4Scene.from_proto(wire).reanchor(
            (1.0, 2.0, 0.6), reanchor_model_data=lambda _, m: {"old_to_new": m}
        )
        turned.validate()
    else:
        with pytest.raises(ValueError):
            T4Scene.from_proto(wire)
    assert (result.returncode == 0) == valid, result.stderr


def test_existing_wire_heading_round_trips_through_both_sdks(cpp_exchange, rich_scene, tmp_path):
    wire = rich_scene.to_proto()
    pose = wire.map.global_origin
    pose.x, pose.y, pose.cos_yaw, pose.sin_yaw = 10, 20, -0.6, -0.8
    scene = T4Scene.from_proto(wire)
    np.testing.assert_allclose(scene.map.global_origin, [10, 20, np.arctan2(-0.8, -0.6)])
    source, output = tmp_path / "in", tmp_path / "out"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, source, output], check=True)
    for encoded in (scene.to_proto(), pb.T4Scene.FromString(output.read_bytes())):
        origin = encoded.map.global_origin
        np.testing.assert_allclose(
            [origin.x, origin.y, origin.cos_yaw, origin.sin_yaw],
            [10, 20, -0.6, -0.8],
            atol=1e-15,
            rtol=0,
        )


def test_tags_normalized_in_both_decoders(cpp_exchange, rich_scene, tmp_path):
    wire = rich_scene.to_proto()
    wire.scene_metadata.MergeFromString(b"\x1a\x08road:wet\x1a\x08road:wet\x1a\x0dseason:winter")
    expected = ("road:wet", "season:winter")
    assert T4Scene.from_proto(wire).scene_metadata.tags == expected
    source, output = tmp_path / "scene.pb", tmp_path / "decoded.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, source, output], check=True)
    assert tuple(pb.T4Scene.FromString(output.read_bytes()).scene_metadata.tags) == expected


def _plans(scene):
    poses = np.zeros((2, 3, 3))
    poses[..., 0] = [1.0, 2.0, 3.0]
    poses[1, :, 1:] = [[0.1, 0.01], [0.2, 0.02], [0.3, 0.03]]
    return PlanningOutputs(
        PlanningOutputMetadata(scene.scene_metadata.scene_id, OutputProducer("planner", "r1")),
        outputs=[
            PlanningOutput(
                scene.timestamps_ns[scene.current_index],
                100_000_000,
                poses,
                np.array([0.75, 0.25]),
                3,
                longitudinal_velocity_mps=np.array([[2.0, 1.0, 0.0], [0.0, -1.0, -1.5]]),
                acceleration_mps2=np.array([[-1.0, -1.0, 0.0], [0.0, -1.0, -0.5]]),
                front_wheel_angle_rad=np.zeros((2, 3)),
            ),
            PlanningOutput(-5, 1, poses[:1, :1]),
        ],
    )


def test_control_targets_roundtrip_through_cpp(cpp_exchange, tmp_path):
    from t4scene import ControlOutput
    from t4scene.protobuf import control_output_pb2

    command = ControlOutput(0, 0.15, -2.5, acceleration_mps2=0.0, jerk_mps3=-1.4)
    source, output = tmp_path / "control.pb", tmp_path / "output.pb"
    source.write_bytes(command.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, "--control", str(source), str(output)], check=True)
    actual = control_output_pb2.ControlOutput.FromString(output.read_bytes())
    assert ControlOutput.from_proto(actual) == command
    assert actual.HasField("acceleration_mps2")
    assert not actual.HasField("steering_tire_rotation_rate_radps")


def test_control_batch_roundtrip_through_cpp(cpp_exchange, tmp_path):
    from t4scene import ControlOutput, ControlOutputMetadata, ControlOutputs
    from t4scene.protobuf import control_outputs_pb2

    batch = ControlOutputs(
        ControlOutputMetadata("drive/1", OutputProducer("follower", "r1")),
        [
            ControlOutput(0, 0.05, 4.0, acceleration_mps2=0.0),
            ControlOutput(30_000_000, 0.04, 4.0, steering_tire_rotation_rate_radps=0.0),
        ],
    )
    source, output = tmp_path / "controls.pb", tmp_path / "out.pb"
    source.write_bytes(batch.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, "--controls", source, output], check=True)
    wire = control_outputs_pb2.ControlOutputs.FromString(output.read_bytes())
    assert ControlOutputs.from_proto(wire) == batch


@pytest.mark.parametrize("case", ["missing_meta", "empty_scene", "producer", "duplicate", "target"])
def test_both_decoders_reject_invalid_controls(cpp_exchange, tmp_path, case):
    from t4scene import ControlOutput, ControlOutputMetadata, ControlOutputs

    wire = ControlOutputs(ControlOutputMetadata("drive/1"), [ControlOutput(0, 0.0, 4.0)]).to_proto()
    if case == "missing_meta":
        wire.ClearField("meta")
    elif case == "empty_scene":
        wire.meta.scene_id = ""
    elif case == "producer":
        wire.meta.producer.name = ""
    elif case == "duplicate":
        wire.outputs.add().CopyFrom(wire.outputs[0])
    else:
        wire.outputs[0].velocity_mps = float("inf")
    with pytest.raises(ValueError):
        ControlOutputs.from_proto(wire)
    source = tmp_path / "controls.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run(
        [cpp_exchange, "--controls", source, tmp_path / "out"], capture_output=True
    )
    assert result.returncode == 1


def test_plans_roundtrip_through_cpp(cpp_exchange, rich_scene, tmp_path):
    wire = _plans(rich_scene).to_proto()
    source, output = tmp_path / "plans.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, "--outputs", str(source), str(output)], check=True)
    actual = planning_output_pb2.PlanningOutputs.FromString(output.read_bytes())
    assert actual == wire
    assert PlanningOutputs.from_proto(actual).outputs[0].scores.tolist() == [
        0.75,
        0.25,
    ]


def test_a_plan_made_in_cpp_is_found_by_its_scene_in_python(cpp_exchange, tmp_path):
    scene_file, plans_file = tmp_path / "native.pb", tmp_path / "plans.pb"
    subprocess.run([cpp_exchange, "--make", str(scene_file)], check=True)
    subprocess.run([cpp_exchange, "--outputs", "--make", str(plans_file)], check=True)
    scene = T4Scene.from_proto(pb.T4Scene.FromString(scene_file.read_bytes()))
    plans = PlanningOutputs.from_proto(
        planning_output_pb2.PlanningOutputs.FromString(plans_file.read_bytes())
    )
    assert plans.meta.scene_id == scene.scene_metadata.scene_id
    plan = plans.outputs[0]
    assert (plan.timestamp_ns, plan.interval_ns) == (200, 100)
    assert plan.timestamps_ns().tolist() == [300, 400]
    np.testing.assert_array_equal(plan.poses, [[[1, 0, 0], [2, 0.5, 0.1]]])
    assert plan.scores is None
    np.testing.assert_array_equal(plan.acceleration_mps2, [[0.0, -0.5]])
    assert plan.longitudinal_velocity_mps is None and plan.front_wheel_angle_rad is None


@pytest.mark.parametrize(
    ("anchor", "interval", "times"),
    [
        (0, 100, [100, 200]),  # an explicit zero anchor is valid
        (-(2**63), 2**62, [-(2**62), 0]),  # the offset exceeds int64, the times fit
    ],
)
def test_plan_times_cross_both_codecs_without_overflow(
    cpp_exchange, tmp_path, anchor, interval, times
):
    plan = PlanningOutput(anchor, interval, np.zeros((1, 2, 3)))
    assert plan.timestamps_ns().tolist() == times
    wire = PlanningOutputs(PlanningOutputMetadata("drive/0001"), outputs=[plan]).to_proto()
    assert wire.outputs[0].HasField("timestamp_ns")
    source, output = tmp_path / "plans.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, "--outputs", str(source), str(output)], check=True)
    assert planning_output_pb2.PlanningOutputs.FromString(output.read_bytes()) == wire


@pytest.mark.parametrize(
    "case",
    [
        "interval",
        "scene_id",
        "poses_missing",
        "timestamp_missing",
        "no_meta",
        "no_producer_name",
        "shape",
        "dtype",
        "nan",
        "scores",
        "motion_shape",
        "motion_nonfinite",
        "indicator",
        "twice",
    ],
)
def test_both_decoders_reject_invalid_module_outputs(cpp_exchange, rich_scene, tmp_path, case):
    wire = _plans(rich_scene).to_proto()
    plan = wire.outputs[0]
    if case == "interval":
        plan.interval_ns = 0
    elif case == "scene_id":
        wire.meta.scene_id = ""
    elif case == "no_meta":
        wire.ClearField("meta")
    elif case == "no_producer_name":
        wire.meta.producer.name = ""
    elif case == "poses_missing":
        plan.ClearField("poses")
    elif case == "timestamp_missing":
        plan.ClearField("timestamp_ns")
    elif case == "shape":
        plan.poses.shape[:] = [2, 9]
    elif case == "dtype":
        plan.poses.dtype = common_pb2.NumericArray.FLOAT32
        plan.poses.data = np.zeros((2, 3, 3), dtype="<f4").tobytes()
    elif case == "nan":
        plan.poses.data = np.full((2, 3, 3), np.nan).tobytes()
    elif case == "indicator":
        plan.turn_indicator = 5
    elif case == "motion_shape":
        plan.longitudinal_velocity_mps.shape[:] = [3, 2]
    elif case == "motion_nonfinite":
        plan.front_wheel_angle_rad.data = np.full((2, 3), np.inf).tobytes()
    elif case == "scores":
        plan.scores.shape[:] = [1]
        plan.scores.data = np.zeros(1).tobytes()
    else:
        wire.outputs[1].CopyFrom(plan)
    with pytest.raises(ValueError):
        PlanningOutputs.from_proto(wire)
    source = tmp_path / "invalid.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run(
        [cpp_exchange, "--outputs", source, tmp_path / "out"], capture_output=True
    )
    assert result.returncode != 0 and result.stderr


@pytest.mark.parametrize(
    "case",
    [
        "no_meta",
        "scene_id",
        "producer_name",
        "revision",
        "duplicate_time",
        "missing_time",
        "probability",
        "public_label",
        "duplicate_track",
    ],
)
def test_both_decoders_reject_invalid_perception_outputs(cpp_exchange, tmp_path, case):
    row = PerceptionOutput(
        10,
        boxes=Detections(
            BoxObjects(np.zeros((1, 3)), labels=np.array([2]), track_ids=["box"]),
            label_probabilities=np.array([0.75]),
        ),
        cylinders=Detections(CylinderObjects(np.zeros((1, 3)), track_ids=["cylinder"])),
    )
    batch = PerceptionOutputs(
        PerceptionOutputMetadata("scene", OutputProducer("tracker", "v1")), [row]
    )
    wire = batch.to_proto()
    observation = wire.outputs[0]
    if case == "no_meta":
        wire.ClearField("meta")
    elif case == "scene_id":
        wire.meta.scene_id = ""
    elif case == "producer_name":
        wire.meta.producer.name = ""
    elif case == "revision":
        wire.meta.producer.revision = ""
    elif case == "duplicate_time":
        wire.outputs.add().CopyFrom(observation)
    elif case == "missing_time":
        observation.ClearField("timestamp_ns")
    elif case == "probability":
        observation.boxes.label_probabilities.data = np.array([1.5], dtype="<f8").tobytes()
    elif case == "public_label":
        observation.boxes.objects.labels.data = np.array([99], dtype="<i8").tobytes()
    elif case == "duplicate_track":
        observation.cylinders.objects.track_ids.values[0].value = "box"
    with pytest.raises(ValueError):
        PerceptionOutputs.from_proto(wire)
    source = tmp_path / "perception.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run(
        [cpp_exchange, "--perception", source, tmp_path / "out"], capture_output=True
    )
    assert result.returncode != 0 and result.stderr


@pytest.mark.parametrize("empty", [True, False])
def test_perception_batch_roundtrip(cpp_exchange, rich_scene, tmp_path, empty):
    objects = rich_scene.annotations.at(rich_scene.current_index)

    def group(geometry):
        n = len(geometry)
        return Detections(geometry, np.ma.array(np.full(n, 0.75), mask=np.arange(n) == 1))

    source_id = 2**32 - 1
    names = {source_id: "pedestrian.child", 13: "barrel", 0: "cone"}
    objects.boxes.source_label = np.ma.array(
        np.full(len(objects.boxes), source_id, dtype=">i8"), mask=np.arange(len(objects.boxes)) == 1
    )
    objects.polygons.source_label = np.full(len(objects.polygons), 0)
    cylinders = CylinderObjects(np.zeros((1, 3)), source_label=np.array([13]))
    objects.boxes.labels = np.ma.array(
        np.zeros(len(objects.boxes), dtype=np.int64), mask=np.arange(len(objects.boxes)) == 0
    )
    detection = PerceptionOutput(
        7,
        boxes=group(objects.boxes),
        cylinders=group(cylinders),
        polygons=group(objects.polygons),
    )
    batch = PerceptionOutputs(
        PerceptionOutputMetadata(
            rich_scene.scene_metadata.scene_id,
            OutputProducer("tracker"),
            names,
        ),
        [] if empty else [replace(detection, timestamp_ns=0), detection],
    )
    source, target = tmp_path / "perception.pb", tmp_path / "restored.pb"
    source.write_bytes(batch.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, "--perception", source, target], check=True)
    decoded = PerceptionOutputs.from_proto(
        perception_output_pb2.PerceptionOutputs.FromString(target.read_bytes())
    )
    assert decoded.to_proto() == batch.to_proto()
    assert decoded.meta.source_label_names == names
    key = perception_output_pb2.PerceptionOutputMetadata.DESCRIPTOR.fields_by_name[
        "source_label_names"
    ].message_type.fields_by_name["key"]
    assert key.type == key.TYPE_UINT32
    for row in decoded.outputs:
        assert row.boxes.objects.labels.tolist()[:2] == [None, 0]
        assert row.boxes.objects.source_label.tolist()[:2] == [source_id, None]
        assert row.cylinders.objects.source_label.tolist() == [13]
        assert row.polygons.objects.source_label.tolist() == [0] * len(objects.polygons)
    assert "outputs" not in rich_scene.to_proto().DESCRIPTOR.fields_by_name


@pytest.mark.parametrize(
    "names,ids",
    [({5: ""}, []), ({}, [0]), ({1: "car"}, [0]), ({7: "car"}, [8])],
)
def test_invalid_perception_vocabulary(cpp_exchange, tmp_path, names, ids):
    rows = [
        PerceptionOutput(
            i,
            boxes=Detections(
                BoxObjects(np.zeros((1, 3)), source_label=np.array([source_id], dtype=np.int16))
            ),
        )
        for i, source_id in enumerate(ids)
    ]
    batch = PerceptionOutputs(PerceptionOutputMetadata("scene", source_label_names=names), rows)
    wire = batch.to_proto(validate=False)
    with pytest.raises(ValueError, match="source_label"):
        PerceptionOutputs.from_proto(wire)
    source = tmp_path / "invalid.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run(
        [cpp_exchange, "--perception", source, tmp_path / "out"], capture_output=True
    )
    assert result.returncode != 0 and b"source_label" in result.stderr


def test_annotations_keep_released_field_number(cpp_exchange, rich_scene, tmp_path):
    wire = rich_scene.to_proto()
    field = wire.DESCRIPTOR.fields_by_name["annotations"]
    assert (field.number, field.json_name) == (6, "annotations")
    assert wire.HasField("annotations")
    rich_scene.annotations = None
    wire = rich_scene.to_proto()
    assert not wire.HasField("annotations")
    source, target = tmp_path / "without-gt.pb", tmp_path / "restored.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, source, target], check=True)
    assert T4Scene.from_proto(pb.T4Scene.FromString(target.read_bytes())).annotations is None


def test_v010_object_annotation_binary_roundtrip(cpp_exchange, tmp_path):
    # Encoded by protoc using the 0.1.0 release schema (aef44be). A box at
    # (1, 0, 0) in the first frame; no object annotation in the second.
    released = bytes.fromhex(
        "0a0a0a087265636f72646564121708031201021a1000000000000000000a00000000000000"
        "32520a240a220a200805120201031a18000000000000f03f000000000000000000000000"
        "00000000120908011201021a0201001a1f08031201031a18000000000000000001000000"
        "000000000100000000000000"
    )
    scene = T4Scene.from_proto(pb.T4Scene.FromString(released))
    assert scene.annotations.at(0).boxes.positions.tolist() == [[1.0, 0.0, 0.0]]
    assert scene.annotations.at(1) is None
    assert scene.to_proto().SerializeToString() == released
    source, target = tmp_path / "v010.pb", tmp_path / "current.pb"
    source.write_bytes(released)
    subprocess.run([cpp_exchange, source, target], check=True)
    assert target.read_bytes() == released
