import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData, MapReference, map_to_scene, traffic_light_group_ids
from t4scene.data.objects import Objects, ObjectSequence, BoxObjects, PolygonObjects


def test_space_change_preserves_time_and_shared_map(packed_scene):
    scene = packed_scene
    scene.global_origin_3d = np.array(
        [[0.0, -1.0, 0.0, 20.0], [1.0, 0.0, 0.0, 30.0], [0, 0, 1, 0], [0, 0, 0, 1]]
    )
    scene.map = MapReference(
        "a" * 64, scope="full", has_elevation=True, global_origin=np.array([20.0, 33.0, np.pi / 2])
    )
    old_map = map_to_scene(scene)
    np.testing.assert_allclose(old_map[:3, 3], [3, 0, 0])
    scene.model_data = {"point": np.array([4.0, 5.0, 2.0, 1.0])}
    with pytest.raises(ValueError, match="callback"):
        scene.reanchor((3, 4, np.pi / 2))
    seen = []

    def transform(payload, old_to_new):
        seen.append(old_to_new)
        return {"point": old_to_new @ payload["point"]}

    local = scene.reanchor((3, 4, np.pi / 2), reanchor_model_data=transform)
    assert len(seen) == 1
    np.testing.assert_allclose(local.model_data["point"], [1, -1, 2, 1])
    np.testing.assert_allclose(map_to_scene(local.current_frame), seen[0] @ old_map, atol=1e-12)
    assert local.map is scene.map and local.timestamps_ns is scene.timestamps_ns
    assert local.routes is scene.routes and local.traffic_lights is scene.traffic_lights
    np.testing.assert_array_equal(scene.model_data["point"], [4, 5, 2, 1])


def test_masks_and_default_origin():
    pose = np.ma.array(np.eye(4)[None], mask=False)
    pose[0, :2, 3] = [4, 5]
    pose[0, 2, 3] = np.ma.masked
    scene = T4Scene(
        SceneMetadata("mask"),
        np.array([0]),
        0,
        ego=EgoSequence(
            poses_3d=pose, velocities_3d=np.ma.array([[2.0, 7.0, 9.0]], mask=[[0, 1, 0]])
        ),
    )
    local = scene.reanchor()
    np.testing.assert_allclose(local.ego.poses_3d[0, :2, 3], 0)
    assert np.ma.is_masked(local.ego.poses_3d[0, 2, 3])
    local = scene.reanchor((0, 0, np.pi / 2))
    np.testing.assert_array_equal(local.ego.velocities_3d.mask, [[1, 0, 0]])
    np.testing.assert_allclose(local.ego.velocities_3d.compressed(), [-2, 9])
    local.validate()
    scene.ego.available = np.array([False])
    with pytest.raises(ValueError, match="ego pose"):
        scene.reanchor()
    with pytest.raises(ValueError, match="registration"):
        map_to_scene(scene)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_reanchor_subtracts_large_projected_origins_before_rotating(backend):
    origin = np.array([500_000, 4_500_000], dtype=np.float32)
    c, s = np.cos(0.7), np.sin(0.7)
    relative_vertices = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    poses[:, :2, :2] = np.array([[c, -s], [s, c]])
    poses[:, :2, 3] = origin + relative_vertices[[0, 3]]
    vertices = origin + relative_vertices
    positions = poses[1:2, :3, 3].copy()
    if backend == "torch":
        torch = pytest.importorskip("torch")
        poses, vertices, positions = map(torch.from_numpy, (poses, vertices, positions))
    scene = T4Scene(
        SceneMetadata("projected"),
        np.array([0, 1]),
        0,
        ego=EgoSequence(poses_3d=poses),
        goal_poses_3d=poses,
        annotations=ObjectSequence.from_frames(
            [
                Objects(
                    polygons=PolygonObjects(
                        positions=positions,
                        vertices=vertices,
                        offsets=np.array([0, 4]),
                        footprint_available=np.array([True]),
                    )
                ),
                None,
            ]
        ),
    )
    scene.validate()
    local = scene.reanchor()
    local.validate()
    expected = relative_vertices @ np.array([[c, -s], [s, c]])
    np.testing.assert_allclose(local.ego.poses_3d[:, :2, 3], expected[[0, 3]], atol=1e-7)
    np.testing.assert_allclose(local.goal_poses_3d[:, :2, 3], expected[[0, 3]], atol=1e-7)
    np.testing.assert_allclose(
        local.annotations.values.polygons.positions[0, :2], expected[3], atol=1e-7
    )
    np.testing.assert_allclose(local.annotations.values.polygons.vertices, expected, atol=1e-7)


def test_reanchor_keeps_float64_anchor_offset_in_float32_tensor_geometry():
    torch = pytest.importorskip("torch")
    points = torch.tensor([[500_000, 4_500_000.5, 0]], dtype=torch.float32, requires_grad=True)
    origin = torch.tensor([500_000, 4_500_000.25, 0], dtype=torch.float64, requires_grad=True)
    scene = T4Scene(
        SceneMetadata("wide-origin"),
        np.array([0]),
        0,
        annotations=ObjectSequence.from_frames([Objects(boxes=BoxObjects(points))]),
    )
    positions = scene.reanchor(origin).annotations.values.boxes.positions
    torch.testing.assert_close(positions, points.new_tensor([[0, 0.25, 0]]))
    positions[0, 1].backward()
    torch.testing.assert_close(points.grad, points.new_tensor([[0, 1, 0]]))
    torch.testing.assert_close(origin.grad, origin.new_tensor([0, -1, 0]))


def test_reanchor_canonicalizes_rigid_rows_without_changing_pose_masks():
    registration = np.eye(4)
    registration[3, 0] = 1e-9
    goals = np.ma.array(np.stack([registration, np.eye(4)]), mask=False)
    goals[1] = np.ma.masked
    poses = np.ma.array(np.repeat(np.eye(4)[None], 2, axis=0), mask=False)
    poses[0, 3, 3] = np.ma.masked
    scene = T4Scene(
        SceneMetadata("rigid-row"),
        np.array([0, 1]),
        0,
        global_origin_3d=registration,
        goal_poses_3d=goals,
        ego=EgoSequence(poses_3d=poses),
    )
    scene.validate()
    local = scene.reanchor((100_000, 0, 0))
    np.testing.assert_array_equal(local.global_origin_3d[3], [0, 0, 0, 1])
    np.testing.assert_array_equal(local.goal_pose_3d[:3, :3], np.eye(3))
    np.testing.assert_array_equal(local.goal_pose_3d[3], [0, 0, 0, 1])
    np.testing.assert_array_equal(local.goal_poses_3d.mask, goals.mask)
    np.testing.assert_array_equal(local.ego.poses_3d.mask, poses.mask)
    np.testing.assert_array_equal(local.ego.poses_3d[0, :3, 3], [-100_000, 0, 0])
    T4Scene.from_proto(local.to_proto()).validate()


def test_reanchor_keeps_missing_route_poses_independent_of_known_rows():
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [500_001, 4_500_002, 3]
    goals = np.ma.array(np.stack([pose, pose]), mask=False)
    goals[0] = np.ma.masked
    goals.data[0] = np.inf
    scene = T4Scene(
        SceneMetadata("route-poses"),
        np.array([0, 1]),
        1,
        goal_poses_3d=goals,
        start_poses_3d=goals[::-1],
    )
    with np.errstate(invalid="raise"):
        local = scene.reanchor((500_000.25, 4_500_000.25, np.pi / 2))
    local.validate()
    expected = [[0, 1, 0, 1.75], [-1, 0, 0, -0.75], [0, 0, 1, 3], [0, 0, 0, 1]]
    np.testing.assert_allclose(local.goal_pose_3d, expected, atol=1e-12)
    np.testing.assert_allclose(local.frame_at(0).start_pose_3d, expected, atol=1e-12)
    assert local.frame_at(0).goal_pose_3d is None
    assert local.start_pose_3d is None
    np.testing.assert_array_equal(goals[1], pose)


def test_reanchor_leaves_ego_height_out_of_planar_motion():
    poses = np.ma.array(np.stack([np.eye(4), np.eye(4)]), mask=False)
    # An unavailable row can contain arbitrary data even with no component masks.
    poses[:, 2, 3] = [np.inf, -0.0]
    scene = T4Scene(
        SceneMetadata("ego-height"),
        np.array([0, 1]),
        1,
        ego=EgoSequence(poses_3d=poses, available=np.array([False, True])),
    )
    scene.validate()
    with np.errstate(invalid="raise"):
        local = scene.reanchor((1.0, 2.0, np.pi / 4))
    assert local.frame_at(0).ego_status is None
    height = local.ego.poses_3d[1, 2, 3]
    assert height == 0 and np.signbit(height)


def test_reanchor_does_not_translate_missing_poses_before_rotation():
    # Rotating the offset from a placeholder at (0, 0) would overflow.
    goals = np.ma.array(np.stack([np.eye(4), np.eye(4)]), mask=False)
    goals[0] = np.ma.masked
    goals[1, :2, 3] = 1.7e308
    scene = T4Scene(SceneMetadata("far"), np.array([0, 1]), 1, goal_poses_3d=goals)
    with np.errstate(over="raise"):
        local = scene.reanchor((1.7e308, 1.7e308, np.pi / 4))
    assert local.frame_at(0).goal_pose_3d is None
    np.testing.assert_array_equal(local.goal_pose_3d[:2, 3], [0, 0])


def test_reanchor_preserves_object_footprint_under_autocast():
    torch = pytest.importorskip("torch")
    vertices = torch.tensor(
        [[1000.0, 1000.0], [1001.0, 1000.0], [1001.0, 1001.0], [1000.0, 1001.0]]
    )
    positions = torch.tensor([[1001.0, 1001.0, 0.0]])
    scene = T4Scene(
        SceneMetadata("autocast-footprint"),
        np.array([0]),
        0,
        annotations=ObjectSequence.from_frames(
            [
                Objects(
                    polygons=PolygonObjects(
                        positions=positions,
                        vertices=vertices,
                        offsets=np.array([0, 4]),
                        footprint_available=np.array([True]),
                    )
                )
            ]
        ),
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        local = scene.reanchor((0, 0, 0))
    polygons = local.annotations.values.polygons
    torch.testing.assert_close(polygons.vertices, vertices, rtol=0, atol=0)
    torch.testing.assert_close(polygons.positions, positions, rtol=0, atol=0)
    local.validate()


def test_lane_query_returns_every_mapped_light(native_road):
    from lanelet2 import core

    lane = native_road.laneletLayer[20]
    second = core.TrafficLight(
        31, core.AttributeMap(), [native_road.lineStringLayer[14]], native_road.lineStringLayer[13]
    )
    lane.addRegulatoryElement(second)
    native_road.add(second)
    assert traffic_light_group_ids(MapData(native_road, scope="full", has_elevation=True), 20) == [
        30,
        31,
    ]
    with pytest.raises(ValueError, match="loaded map"):
        traffic_light_group_ids(MapReference("a" * 64, scope="full", has_elevation=True), 20)


def test_tensor_geometry_keeps_device_and_gradient():
    torch = pytest.importorskip("torch")
    values = torch.tensor([[2.0, 3.0, 4.0]], requires_grad=True)
    scene = T4Scene(
        SceneMetadata("tensor"), np.array([0]), 0, ego=EgoSequence(velocities_3d=values)
    )
    yaw = torch.tensor(0.4, requires_grad=True)
    local = scene.reanchor(torch.stack((yaw * 0, yaw * 0, yaw)))
    output = local.ego.velocities_3d
    assert output.device == values.device and output.dtype == values.dtype
    output[0, 0].backward()
    torch.testing.assert_close(
        values.grad, torch.tensor([[np.cos(0.4), np.sin(0.4), 0.0]], dtype=values.dtype)
    )
    assert yaw.grad is not None


@pytest.mark.parametrize("use_ego_pose", [False, True])
def test_fixed_tensor_origin_preserves_missing_goal_rows(use_ego_pose):
    torch = pytest.importorskip("torch")
    x, y, yaw = 1.0, 2.0, 0.5
    c, s = np.cos(yaw), np.sin(yaw)
    pose = torch.tensor([[[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]])
    original = np.eye(4)
    original[:3, 3] = [10.0, 5.0, 2.0]
    goals = np.ma.array(np.stack((original, np.eye(4))), mask=False)
    goals[1] = np.ma.masked
    scene = T4Scene(
        SceneMetadata("masked-goal"),
        np.array([0, 10]),
        0,
        ego=EgoSequence(poses_3d=pose.repeat(2, 1, 1)),
        goal_poses_3d=goals,
    )
    anchor = None if use_ego_pose else torch.tensor([x, y, yaw], dtype=torch.float64)
    local = scene.reanchor(anchor)
    expected = np.array(
        [[c, s, 0, 9 * c + 3 * s], [-s, c, 0, -9 * s + 3 * c], [0, 0, 1, 2], [0, 0, 0, 1]]
    )
    np.testing.assert_allclose(local.goal_pose_3d, expected, atol=1e-12)
    assert local.frame_at(1).goal_pose_3d is None
    np.testing.assert_array_equal(local.goal_poses_3d.mask, goals.mask)
    np.testing.assert_array_equal(goals[0], original)
    local.validate()


def test_differentiable_origin_cannot_drop_a_goal_mask():
    torch = pytest.importorskip("torch")
    scene = T4Scene(
        SceneMetadata("masked-goal"),
        np.array([0]),
        0,
        goal_poses_3d=np.ma.masked_all((1, 4, 4)),
    )
    with pytest.raises(ValueError, match="requires a fixed origin"):
        scene.reanchor(torch.zeros(3, requires_grad=True))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "field_dtype, anchor_dtype",
    [(np.float64, "float32"), (np.float32, "float64"), (np.float32, "float32")],
)
def test_numpy_fields_keep_precision_with_tensor_origin(device, field_dtype, anchor_dtype):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    points = np.array([[86123.456789, 4_500_000, 1.0]], dtype=field_dtype)
    goals = np.eye(4, dtype=field_dtype)[None]
    goals[0, :3, 3] = points[0]
    scene = T4Scene(
        SceneMetadata("mixed-precision"),
        np.array([0]),
        0,
        annotations=ObjectSequence.from_frames([Objects(boxes=BoxObjects(points))]),
        goal_poses_3d=goals,
        global_origin_3d=np.eye(4),
    )
    coordinates = (86100.0, 0.25, 0.375)
    reference = scene.reanchor(coordinates)
    origin = torch.tensor(
        coordinates, device=device, dtype=getattr(torch, anchor_dtype), requires_grad=True
    )
    result = scene.reanchor(origin)
    outputs = (
        result.annotations.values.boxes.positions,
        result.goal_poses_3d,
        result.global_origin_3d,
        result.global_origin,
    )
    expected = (
        reference.annotations.values.boxes.positions,
        reference.goal_poses_3d,
        reference.global_origin_3d,
        reference.global_origin,
    )
    local_dtype = torch.from_numpy(
        np.empty((), dtype=np.result_type(field_dtype, anchor_dtype))
    ).dtype
    for actual, array, dtype in zip(
        outputs, expected, (local_dtype, local_dtype, torch.float64, torch.float64), strict=True
    ):
        assert actual.dtype == dtype and actual.device == origin.device and actual.requires_grad
        if dtype == torch.float64:
            np.testing.assert_allclose(actual.detach().cpu(), array, rtol=0, atol=5e-10)
        else:
            np.testing.assert_allclose(actual.detach().cpu(), array, rtol=2e-7, atol=1e-7)
    outputs[0][0, 0].backward()
    c, s = np.cos(coordinates[2]), np.sin(coordinates[2])
    dx, dy = points[0, :2] - coordinates[:2]
    torch.testing.assert_close(origin.grad, origin.new_tensor([-c, -s, -s * dx + c * dy]))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_reanchor_model_data_uses_the_float64_geometry_transform(backend):
    origin = np.array([10_000_000, 10_000_000, 0.7], dtype=np.float32)
    c, s = np.cos(float(origin[2])), np.sin(float(origin[2]))
    point = np.array([10_000_010, 10_000_010, 0, 1], dtype=np.float64)
    goal = np.eye(4)[None]
    goal[0, :, 3] = point
    if backend == "torch":
        torch = pytest.importorskip("torch")
        origin = torch.tensor(origin, requires_grad=True)
        point = torch.from_numpy(point)
        goal = torch.from_numpy(goal)

    scene = T4Scene(
        SceneMetadata("model-transform"),
        np.array([0]),
        0,
        goal_poses_3d=goal,
        model_data={"point": point},
    )

    def transform(payload, old_to_new):
        return {"point": old_to_new @ payload["point"]}

    local = scene.reanchor(origin, reanchor_model_data=transform)
    goal_xy = local.goal_pose_3d[:2, 3]
    model_xy = local.model_data["point"][:2]
    if backend == "torch":
        assert model_xy.dtype == torch.float64 and model_xy.device == origin.device
        model_xy[0].backward()
        torch.testing.assert_close(origin.grad, origin.new_tensor([-c, -s, 10 * (c - s)]))
        goal_xy, model_xy = goal_xy.detach().cpu(), model_xy.detach().cpu()
    np.testing.assert_allclose(goal_xy, [10 * (c + s), 10 * (c - s)], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model_xy, goal_xy, rtol=0, atol=1e-8)


@pytest.mark.parametrize("spatial_map", [False, True])
@pytest.mark.parametrize(("dtype", "map_x"), [(np.uint32, 90), (np.int8, -100)])
def test_integer_map_displacement_matches_wire_round_trip(spatial_map, dtype, map_x):
    scene_origin = np.eye(4, dtype=dtype)
    scene_origin[0, 3] = 100
    if spatial_map:
        map_origin = np.eye(4, dtype=dtype)
        map_origin[0, 3] = map_x
        registration = {"global_origin_3d": map_origin}
    else:
        registration = {"global_origin": np.array([map_x, 0, 0], dtype=dtype)}
    scene = T4Scene(
        SceneMetadata("map"),
        np.array([0]),
        0,
        map=MapReference("a" * 64, scope="full", has_elevation=True, **registration),
        global_origin_3d=scene_origin,
    )
    scene.validate()
    expected = np.eye(4)
    expected[0, 3] = map_x - 100
    np.testing.assert_array_equal(map_to_scene(scene), expected)
    np.testing.assert_array_equal(map_to_scene(scene.current_frame), expected)
    np.testing.assert_array_equal(map_to_scene(T4Scene.from_proto(scene.to_proto())), expected)


def test_map_alignment_requires_scene_registration_even_with_a_registered_map():
    map_data = MapReference(
        "a" * 64, scope="full", has_elevation=True, global_origin=np.array([0, 0, 0])
    )
    scene = T4Scene(SceneMetadata("unregistered"), np.array([0]), 0, map=map_data)
    for record in (scene, scene.current_frame):
        with pytest.raises(ValueError, match="known map and Scene registrations"):
            map_to_scene(record)


@pytest.mark.parametrize("torch_scene", [False, True])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_map_alignment_keeps_the_precision_of_both_registrations(torch_scene, device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip(f"{device} device unavailable")
    double = np.eye(4)
    double[0, 3] = 4_000_000.05
    single = torch.eye(4, dtype=torch.float32, device=device)
    single[0, 3] = 4_000_000.25
    single.requires_grad_()
    scene_origin, map_origin = (single, double) if torch_scene else (double, single)
    scene = T4Scene(
        SceneMetadata("mixed-registration"),
        np.array([0]),
        0,
        global_origin_3d=scene_origin,
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=map_origin),
    )

    result = map_to_scene(scene)
    restored = map_to_scene(T4Scene.from_proto(scene.to_proto()))
    expected_dtype = torch.float32 if device == "mps" else torch.float64
    assert result.dtype == expected_dtype and result.device == single.device
    assert result[0, 3].item() == pytest.approx(-0.2 if torch_scene else 0.2)
    np.testing.assert_allclose(result.detach().cpu().numpy(), restored, atol=1e-8, rtol=0)
    result[0, 3].backward()
    assert single.grad[0, 3] == (-1 if torch_scene else 1)


@pytest.mark.parametrize("legacy_torch", [False, True])
def test_map_alignment_on_a_torch_device_without_autocast(monkeypatch, legacy_torch):
    torch = pytest.importorskip("torch")
    if legacy_torch:
        monkeypatch.delattr(torch.amp.autocast_mode, "is_autocast_available", raising=False)
    registration = torch.eye(4, dtype=torch.float32, device="meta")
    scene = T4Scene(
        SceneMetadata("shape-only"),
        np.array([0]),
        0,
        global_origin_3d=registration,
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=registration),
    )
    result = map_to_scene(scene)
    assert result.device == registration.device
    assert result.dtype == registration.dtype and result.shape == (4, 4)


def test_reanchor_with_integer_quarter_turn_registration():
    origin = np.array([[0, -1, 0, 100], [1, 0, 0, 0], [0, 0, 1, 3], [0, 0, 0, 1]])
    scene = T4Scene(SceneMetadata("map"), np.array([0]), 0, global_origin_3d=origin)
    shifted = scene.reanchor((0.0, 1.0, 0.0))
    expected = origin.copy()
    expected[0, 3] = 99
    np.testing.assert_array_equal(shifted.global_origin_3d, expected)


@pytest.mark.parametrize("backend", ["numpy", "torch", "mixed"])
@pytest.mark.parametrize("x", [2**54, 2**63])
@pytest.mark.parametrize("spatial_map", [False, True])
def test_map_displacement_between_adjacent_wide_integer_origins(backend, x, spatial_map):
    scene_origin = np.eye(4, dtype=np.uint64)
    scene_origin[0, 3] = x
    if spatial_map:
        map_field = "global_origin_3d"
        map_origin = np.eye(4, dtype=np.int64)
        map_origin[0, 3] = x - 1
    else:
        map_field = "global_origin"
        map_origin = np.array([x - 1, 0, 0], dtype=np.int64)
    if backend in {"torch", "mixed"}:
        torch = pytest.importorskip("torch")
        map_origin = torch.from_numpy(map_origin)
        if backend == "torch":
            if not hasattr(torch, "uint64"):
                pytest.skip("Torch build does not support uint64")
            scene_origin = torch.from_numpy(scene_origin)
    scene = T4Scene(
        SceneMetadata("nearby"),
        np.array([0]),
        0,
        map=MapReference("a" * 64, scope="full", has_elevation=True, **{map_field: map_origin}),
        global_origin_3d=scene_origin,
    )
    assert map_to_scene(scene)[0, 3] == -1
    assert map_to_scene(scene.current_frame)[0, 3] == -1


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reanchor_goal_with_half_precision_origin_is_differentiable(dtype):
    torch = pytest.importorskip("torch")
    goals = torch.eye(4, dtype=torch.float64)[None]
    goals[0, :2, 3] = torch.tensor([2.0, 3.0])
    goals.requires_grad_()
    origin = torch.tensor([0.0, 0.0, 0.7], dtype=getattr(torch, dtype), requires_grad=True)
    scene = T4Scene(SceneMetadata("half"), np.array([0]), 0, goal_poses_3d=goals)
    local = scene.reanchor(origin)
    local.validate()
    assert local.goal_poses_3d.dtype == goals.dtype
    assert local.goal_poses_3d.device == goals.device
    local.goal_pose_3d[0, 3].backward()
    assert origin.grad[2].abs() > 0 and goals.grad[0, 1, 3].abs() > 0


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
def test_reanchor_keeps_rigid_geometry_serializable_under_autocast(dtype):
    torch = pytest.importorskip("torch")
    dtype = getattr(torch, dtype)
    pose = torch.eye(4).to(dtype=dtype).requires_grad_()
    orientation = torch.tensor([[0, 0, 0, 1]], dtype=dtype)
    annotations = ObjectSequence.from_frames(
        [Objects(boxes=BoxObjects(torch.zeros((1, 3)), orientations=orientation))]
    )
    scene = T4Scene(
        SceneMetadata("rigid-geometry"),
        np.array([0]),
        0,
        ego=EgoSequence(poses_3d=pose[None], velocities_3d=pose.new_tensor([[1, 2, 0]])),
        goal_poses_3d=pose[None],
        global_origin_3d=pose,
        annotations=annotations,
    )
    origin = torch.tensor([0.0, 0.0, 0.7], dtype=torch.float32, requires_grad=True)
    scene.validate()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        local = scene.reanchor(origin)
        speed = local.ego.longitudinal_speeds

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert local.goal_poses_3d.dtype == work_dtype
    torch.testing.assert_close(speed, torch.ones(1, dtype=work_dtype))
    assert local.ego.poses_3d.dtype == work_dtype
    assert local.global_origin_3d.dtype == torch.float64
    assert local.annotations.values.boxes.orientations.dtype == work_dtype
    restored = T4Scene.from_proto(local.to_proto())
    assert restored.goal_pose_3d[0, 0] == pytest.approx(np.cos(0.7))
    local.goal_pose_3d[0, 0].backward()
    assert origin.grad[2].abs() > 0 and pose.grad[0, 0].abs() > 0


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_reanchoring_the_scene_to_the_map_origin_aligns_the_map(device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip(f"{device} device unavailable")
    registration = torch.eye(4, device=device)
    registration[1, 3] = 4_500_000
    registration.requires_grad_()
    map_origin = np.eye(4)
    map_origin[1, 3] = 4_500_000.25
    scene = T4Scene(
        SceneMetadata("map-origin"),
        np.array([0]),
        0,
        global_origin_3d=registration,
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=map_origin),
    )
    anchor = torch.tensor([0.0, 0.25, 0.0], dtype=torch.float32, device=device, requires_grad=True)
    local = scene.reanchor(anchor)
    world = local.global_origin_3d
    assert world.dtype == torch.float64
    assert world.device.type == "cpu"
    np.testing.assert_array_equal(world.detach().cpu().numpy(), map_origin)
    np.testing.assert_array_equal(map_to_scene(local).detach().cpu().numpy(), np.eye(4))
    world[1, 3].backward()
    assert registration.grad[1, 3].item() == anchor.grad[1].item() == 1


def test_numpy_float32_registration_preserves_a_local_quarter_metre():
    world = np.eye(4, dtype=np.float32)
    world[1, 3] = 4_500_000
    scene = T4Scene(SceneMetadata("projected"), np.array([0]), 0, global_origin_3d=world)
    local = scene.reanchor(np.array([0, 0.25, 0], dtype=np.float32))
    assert local.global_origin_3d[1, 3] == 4_500_000.25


def test_reanchoring_preserves_world_position_and_composes():
    pose = np.eye(4, dtype=np.float32)
    pose[1, 3] = 4_500_000
    scene = T4Scene(
        SceneMetadata("projected"),
        np.array([0]),
        0,
        ego=EgoSequence(poses_3d=pose[None]),
        global_origin_3d=np.eye(4),
    )
    shifted = scene.reanchor((0, 0.25, 0))
    np.testing.assert_array_equal(shifted.global_origin_3d @ shifted.ego.poses_3d[0], pose)
    in_two_steps = shifted.reanchor((0, 4_500_000, 0))
    direct = scene.reanchor((0, 4_500_000.25, 0))
    np.testing.assert_array_equal(in_two_steps.ego.poses_3d, direct.ego.poses_3d)


def test_planar_map_keeps_extended_precision_until_world_origins_are_subtracted():
    if np.finfo(np.longdouble).nmant == np.finfo(np.float64).nmant:
        pytest.skip("longdouble has the same precision as float64")
    registration = np.eye(4)
    registration[0, 3] = 2**52
    origin = np.array([2**52, 0, 0], dtype=np.longdouble)
    origin[0] += np.longdouble(0.25)
    scene = T4Scene(
        SceneMetadata("mixed-precision"),
        np.array([0]),
        0,
        global_origin_3d=registration,
        map=MapReference("a" * 64, scope="full", has_elevation=False, global_origin=origin),
    )
    scene.validate()
    assert map_to_scene(scene)[0, 3] == 0.25


@pytest.mark.parametrize("torch_scene", [False, True])
def test_map_projection_accepts_non_native_float32_registration(torch_scene):
    non_native = np.dtype(np.float32).newbyteorder("S")
    map_origin = np.eye(4, dtype=non_native)
    map_origin[1, 3] = 4_500_000.5
    registration = np.eye(4, dtype=non_native)
    registration[1, 3] = 4_500_000
    point = np.array([0, 1, 0, 1], dtype=np.float32)
    if torch_scene:
        torch = pytest.importorskip("torch")
        registration = torch.from_numpy(registration.astype(np.float32))
        point = torch.from_numpy(point)
    scene = T4Scene(
        SceneMetadata("map-points"),
        np.array([0]),
        0,
        global_origin_3d=registration,
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=map_origin),
    )
    transform = map_to_scene(scene)
    assert transform.dtype == point.dtype
    np.testing.assert_array_equal(transform @ point, [0, 1.5, 0, 1])


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_map_projection_before_and_after_reanchor(device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip(f"{device} device unavailable")
    world = torch.eye(4, device=device, dtype=torch.float32)
    world[1, 3] = 4_500_000
    scene = T4Scene(
        SceneMetadata("map-points"),
        np.array([0]),
        0,
        global_origin_3d=world,
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=world),
    )
    point = world.new_tensor([0, 1, 0, 1])
    torch.testing.assert_close(map_to_scene(scene) @ point, point)
    local = scene.reanchor(world.new_tensor([0, 0.25, 0]))
    transform = map_to_scene(local)
    assert transform.device == point.device
    assert transform.dtype == (torch.float32 if device == "mps" else torch.float64)
    torch.testing.assert_close(
        transform @ point.to(dtype=transform.dtype), transform.new_tensor([0, 0.75, 0, 1])
    )


def test_reanchor_with_integer_radians_matches_floating_point_input():
    boxes = BoxObjects(np.zeros((1, 3)), headings=np.array([0], dtype=np.uint8))
    scene = T4Scene(
        SceneMetadata("integer-radians"),
        np.array([0]),
        0,
        goal_poses_3d=np.eye(4, dtype=np.float32)[None],
        annotations=ObjectSequence.from_frames([Objects(boxes=boxes)]),
    )
    scene.validate()
    local = scene.reanchor(np.array([0, 0, 1], dtype=np.uint8))
    local.validate()
    reference = scene.reanchor((0.0, 0.0, 1.0))
    np.testing.assert_allclose(local.goal_pose_3d, reference.goal_pose_3d)
    assert local.annotations.values.boxes.headings[0] == pytest.approx(-1.0)
