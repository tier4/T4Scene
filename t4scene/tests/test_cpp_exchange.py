"""Python and an installed C++ consumer exchange the same physical data contract."""

import os
import subprocess
from pathlib import Path

from t4scene.data.objects import LabelTaxonomy

import numpy as np
import pytest

from t4scene import T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapReference
from t4scene.data.objects import CylinderObjects, Objects
from t4scene import SceneOutput, SceneOutputs, PlanningOutput
from t4scene.data.perception import PerceptionOutput
from t4scene.data.tag_set import Tag, TagInterval, TagSet, TagTaxonomy, scene_tags
from t4scene.data.route import RouteData, RouteSegment, RouteSequence
from t4scene.data.ego import EgoShape
from t4scene.protobuf import common_pb2, output_pb2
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
    scene.scene_metadata.object_annotation_source = "human"
    scene.scene_metadata.attributes = {"owner.note": "収録", "dataset.collection": "drive-7"}
    scene.scene_metadata.tag_taxonomy = TagTaxonomy(
        "test/events@1", "weather:rain means rainfall during the sample."
    )

    scene.scene_metadata.label_taxonomy = LabelTaxonomy(
        "test/labels@1", {0: "unknown", 1: "vehicle", 2: "car", 3: "truck"}
    )
    objects = scene.object_annotations.at(scene.current_index)
    objects.timestamp_ns = int(scene.timestamps_ns[scene.current_index]) - 2
    scores = np.ma.array(np.full(len(objects), 0.75), mask=np.arange(len(objects)) == 1)
    scene.outputs = SceneOutputs(
        [
            SceneOutput.for_scene(
                scene,
                perception_output=PerceptionOutput(objects, scores),
                planning_output=PlanningOutput(100, np.zeros((1, 2, 3)), timestamp_ns=0),
                attributes={"owner.note": "予測", "evaluation.run_id": "007", "comment": ""},
            )
        ]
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
    b = scene.object_annotations.values.boxes
    n = len(b.positions)
    b.headings = np.zeros(n)
    b.orientations = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    b.velocities = np.zeros((n, 2))
    b.accelerations = np.zeros((n, 2))
    b.labels = np.zeros(n, dtype=np.int64)
    b.dimensions = np.ones((n, 3))
    scene.object_annotations.values.cylinders = CylinderObjects(
        positions=np.zeros((1, 3)),
        dimensions=np.ma.array([[2.5, 2.0, 3.0]], mask=[[False, False, True]]),
        track_ids=[None],
    )
    scene.object_annotations.cylinder_offsets = np.array([0, 1, 1, 1, 1, 1])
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
        "output",
        "planning_output",
        "ego",
        "annotations",
        "perception_output",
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
    assert restored.scene_metadata.attributes == {
        "owner.note": "収録",
        "dataset.collection": "drive-7",
    }
    assert restored.outputs.find(restored).attributes == {
        "owner.note": "予測",
        "evaluation.run_id": "007",
        "comment": "",
    }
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
        wire.object_annotations.box_offsets.mask = b"\1" * 6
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
            actual.object_annotations.values.polygons.vertices,
            expected.object_annotations.values.polygons.vertices,
        ),
        (
            actual.object_annotations.values.boxes.orientations,
            expected.object_annotations.values.boxes.orientations,
        ),
        (map_to_scene(actual), map_to_scene(expected)),
        (actual.model_data["old_to_new"], expected.model_data["old_to_new"]),
    ]:
        np.testing.assert_array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
        np.testing.assert_allclose(np.ma.compressed(a), np.ma.compressed(b), atol=1e-12)


@pytest.mark.parametrize("row", [1, 3])
def test_single_row_route_table(cpp_exchange, rich_scene, tmp_path, row):
    rich_scene.current_index = row
    rich_scene.outputs = None  # The route-only fixture selects a different input decision.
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
        "tag",
        "tag-space",
        "tag-utf8",
        "mixed-tags",
        "tag-version",
        "annotation-source",
    ],
)
def test_both_decoders_reject_invalid_values(cpp_exchange, rich_scene, tmp_path, case):
    scene = rich_scene
    signals = scene.traffic_lights.values
    boxes = scene.object_annotations.values.boxes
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
    elif case == "label":
        boxes.labels[0] = 99
    elif case == "quaternion":
        boxes.orientations[0, 3] = 2
    elif case == "track-id":
        scene.object_annotations.values.cylinders.track_ids = [boxes.track_ids[0]]
    elif case == "polygon":
        points = scene.object_annotations.values.polygons.vertices
        points[[0, 1]] = points[[1, 0]]
    wire = scene.to_proto(validate=False)
    if case == "map-planar":
        wire.map.global_origin.cos_yaw = 0
    if case == "annotation-source":
        wire.scene_metadata.object_annotation_source = 99
    elif case == "tag-version":
        wire.scene_metadata.tag_taxonomy.ClearField("version")
    elif case in ("tag", "tag-space", "tag-utf8", "mixed-tags"):
        # Field 3, wire type 2, as emitted by a v0.1.0 metadata writer.
        legacy = {
            "tag": b"\x1a\x04rain",
            "tag-space": b"\x1a\x0drain:\xe3\x80\x80heavy",
            "tag-utf8": b"\x1a\x06rain:\xff",
            "mixed-tags": b"\x1a\x08road:wet",
        }
        wire.scene_metadata.ClearField("tags")
        if case == "mixed-tags":
            wire.scene_metadata.tags.add(key="weather", value="rain")
        wire.scene_metadata.MergeFromString(legacy[case])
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
    wire.scene_metadata.ClearField("tags")
    released_tags = b"\x1a\x08road:wet\x1a\x08road:wet\x1a\x0dseason:winter"
    wire.scene_metadata.MergeFromString(released_tags)
    source, output = tmp_path / "in", tmp_path / "out"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, source, output], check=True)
    migrated = T4Scene.from_proto(wire)
    for metadata in (
        migrated.to_proto().scene_metadata,
        pb.T4Scene.FromString(output.read_bytes()).scene_metadata,
    ):
        assert metadata.tags
        clean = pb.SceneMetadata()
        clean.CopyFrom(metadata)
        clean.DiscardUnknownFields()
        assert clean == metadata
    expected = migrated.scene_metadata.tags
    assert expected == [Tag("road", "wet"), Tag("season", "winter")]
    assert (
        T4Scene.from_proto(pb.T4Scene.FromString(output.read_bytes())).scene_metadata.tags
        == expected
    )


def _plans(scene):
    poses = np.zeros((2, 3, 3))
    poses[..., 0] = [1.0, 2.0, 3.0]
    poses[1, :, 1:] = [[0.1, 0.01], [0.2, 0.02], [0.3, 0.03]]
    return SceneOutputs(
        [
            SceneOutput.for_scene(
                scene, planning_output=PlanningOutput(100_000_000, poses, np.array([0.75, 0.25]), 3)
            ),
            SceneOutput(
                "another-scene",
                -5,
                planning_output=PlanningOutput(1, poses[:1, :1]),
                attributes={"run": "trial-2"},
            ),
            SceneOutput("perception-only", 0, perception_output=PerceptionOutput(Objects())),
        ]
    )


def test_plans_roundtrip_through_cpp(cpp_exchange, rich_scene, tmp_path):
    wire = _plans(rich_scene).to_proto()
    source, output = tmp_path / "plans.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, "--outputs", str(source), str(output)], check=True)
    actual = output_pb2.SceneOutputs.FromString(output.read_bytes())
    assert actual == wire
    assert SceneOutputs.from_proto(actual).find(rich_scene).planning_output.scores.tolist() == [
        0.75,
        0.25,
    ]


def test_a_plan_made_in_cpp_is_found_by_its_scene_in_python(cpp_exchange, tmp_path):
    scene_file, plans_file = tmp_path / "native.pb", tmp_path / "plans.pb"
    subprocess.run([cpp_exchange, "--make", str(scene_file)], check=True)
    subprocess.run([cpp_exchange, "--outputs", "--make", str(plans_file)], check=True)
    scene = T4Scene.from_proto(pb.T4Scene.FromString(scene_file.read_bytes()))
    plans = SceneOutputs.from_proto(output_pb2.SceneOutputs.FromString(plans_file.read_bytes()))
    plan = plans.find(scene)
    assert plan is not None
    assert (plan.timestamp_ns, plan.planning_output.interval_ns) == (200, 100)
    assert plan.planning_output.timestamps_ns(plan.timestamp_ns).tolist() == [300, 400]
    np.testing.assert_array_equal(plan.planning_output.poses, [[[1, 0, 0], [2, 0.5, 0.1]]])
    assert plan.planning_output.scores is None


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
    plan = SceneOutput(
        "drive/0001", anchor, planning_output=PlanningOutput(interval, np.zeros((1, 2, 3)))
    )
    assert plan.planning_output.timestamps_ns(plan.timestamp_ns).tolist() == times
    wire = SceneOutputs([plan]).to_proto()
    assert wire.outputs[0].HasField("timestamp_ns")
    source, output = tmp_path / "plans.pb", tmp_path / "output.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, "--outputs", str(source), str(output)], check=True)
    assert output_pb2.SceneOutputs.FromString(output.read_bytes()) == wire


@pytest.mark.parametrize(
    "case",
    [
        "interval",
        "scene_id",
        "poses_missing",
        "timestamp_missing",
        "shape",
        "dtype",
        "nan",
        "scores",
        "indicator",
        "twice",
    ],
)
def test_both_decoders_reject_invalid_plans(cpp_exchange, rich_scene, tmp_path, case):
    wire = _plans(rich_scene).to_proto()
    plan = wire.outputs[0]
    if case == "interval":
        plan.planning_output.interval_ns = 0
    elif case == "scene_id":
        plan.scene_id = ""
    elif case == "poses_missing":
        plan.planning_output.ClearField("poses")
    elif case == "timestamp_missing":
        plan.ClearField("timestamp_ns")
    elif case == "shape":
        plan.planning_output.poses.shape[:] = [2, 9]
    elif case == "dtype":
        plan.planning_output.poses.dtype = common_pb2.NumericArray.FLOAT32
        plan.planning_output.poses.data = np.zeros((2, 3, 3), dtype="<f4").tobytes()
    elif case == "nan":
        plan.planning_output.poses.data = np.full((2, 3, 3), np.nan).tobytes()
    elif case == "indicator":
        plan.planning_output.turn_indicator = 5
    elif case == "scores":
        plan.planning_output.scores.shape[:] = [1]
        plan.planning_output.scores.data = np.zeros(1).tobytes()
    else:
        wire.outputs[1].CopyFrom(plan)
    with pytest.raises(ValueError):
        SceneOutputs.from_proto(wire)
    source = tmp_path / "invalid.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run(
        [cpp_exchange, "--outputs", source, tmp_path / "out"], capture_output=True
    )
    assert result.returncode != 0 and result.stderr


S = 1_000_000_000


def _tag_set():
    return TagSet(
        [
            Tag("weather", "rain"),
            Tag("lateral", "follow_lane", interval=TagInterval(0, 25, key_ns=0)),
            Tag("event", "cruising", interval=TagInterval(0, 25)),
            Tag("lateral", "turn_left", interval=TagInterval(25, 45)),
            Tag("event", "stopped", at_ns=30),
            Tag("event", "start", at_ns=0),
            Tag("lateral", "follow_lane", interval=TagInterval(45, 90)),
        ]
    )


def test_tag_sets_roundtrip_through_cpp(cpp_exchange, tmp_path):
    wire = _tag_set().to_proto()
    source, output = tmp_path / "tags.pb", tmp_path / "out.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, "--tags", str(source), str(output)], check=True)
    assert pb.TagSet.FromString(output.read_bytes()) == wire


@pytest.mark.parametrize("scope", ["window", "anchor"])
def test_both_sdks_project_the_same_scene_tags(cpp_exchange, rich_scene, tmp_path, scope):
    tags = _tag_set()
    expected = tags.scene_tags(rich_scene, scope=scope)
    assert expected  # the fixture's rows meet several intervals
    paths = [tmp_path / name for name in ("tags.pb", "scene.pb", "out.pb")]
    paths[0].write_bytes(tags.to_proto().SerializeToString())
    paths[1].write_bytes(rich_scene.to_proto().SerializeToString())
    subprocess.run([cpp_exchange, "--project", *map(str, paths), scope], check=True)
    projected = pb.T4Scene.FromString(paths[2].read_bytes())
    assert scene_tags(T4Scene.from_proto(projected).scene_metadata.tags, rich_scene) == expected


@pytest.mark.parametrize(
    "case", ["order", "empty-interval", "key-at-end", "colon", "space", "twice"]
)
def test_both_decoders_reject_invalid_tag_sets(cpp_exchange, tmp_path, case):
    wire = _tag_set().to_proto()
    tag = wire.tags[1]
    interval = tag.interval
    if case == "order":
        interval.end_ns = -1
    elif case == "empty-interval":
        interval.end_ns = interval.start_ns
    elif case == "key-at-end":
        interval.key_ns = interval.end_ns
    elif case == "colon":
        tag.key = "lat:eral"
    elif case == "space":
        tag.value = "turn\u00a0"
    elif case == "twice":
        wire.tags.add().CopyFrom(tag)
    with pytest.raises(ValueError):
        TagSet.from_proto(wire)
    source = tmp_path / "invalid.pb"
    source.write_bytes(wire.SerializeToString())
    result = subprocess.run([cpp_exchange, "--tags", source, tmp_path / "out"], capture_output=True)
    assert result.returncode != 0 and result.stderr


@pytest.mark.parametrize(
    "perception,planning", [(False, False), (True, False), (False, True), (True, True)]
)
def test_scene_output_is_the_same_message_attached_or_standalone(
    cpp_exchange, rich_scene, tmp_path, perception, planning
):

    batch = rich_scene.outputs
    output = batch.find(rich_scene)
    batch.outputs.append(SceneOutput(output.scene_id, int(rich_scene.timestamps_ns[0])))
    if not perception:
        output.perception_output = None
    if not planning:
        output.planning_output = None
    embedded = rich_scene.to_proto().outputs
    assert embedded == batch.to_proto()
    source, target = tmp_path / "output.pb", tmp_path / "restored.pb"
    source.write_bytes(embedded.SerializeToString())
    subprocess.run([cpp_exchange, "--outputs", source, target], check=True)
    decoded = SceneOutputs.from_proto(output_pb2.SceneOutputs.FromString(target.read_bytes()))
    assert decoded.find(rich_scene).attributes == output.attributes
    assert decoded.to_proto() == embedded
    rich_scene.outputs = None
    assert not rich_scene.to_proto().HasField("outputs")


def test_object_annotations_keep_released_field_number(cpp_exchange, rich_scene, tmp_path):
    wire = rich_scene.to_proto()
    assert wire.DESCRIPTOR.fields_by_name["object_annotations"].number == 6
    assert wire.HasField("object_annotations")
    rich_scene.object_annotations = None
    wire = rich_scene.to_proto()
    assert not wire.HasField("object_annotations")
    source, target = tmp_path / "without-gt.pb", tmp_path / "restored.pb"
    source.write_bytes(wire.SerializeToString())
    subprocess.run([cpp_exchange, source, target], check=True)
    assert T4Scene.from_proto(pb.T4Scene.FromString(target.read_bytes())).object_annotations is None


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
    assert scene.object_annotations.at(0).boxes.positions.tolist() == [[1.0, 0.0, 0.0]]
    assert scene.object_annotations.at(1) is None
    assert scene.to_proto().SerializeToString() == released
    source, target = tmp_path / "v010.pb", tmp_path / "current.pb"
    source.write_bytes(released)
    subprocess.run([cpp_exchange, source, target], check=True)
    assert target.read_bytes() == released
