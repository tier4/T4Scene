import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData, MapReference, map_to_scene, traffic_light_group_ids
from t4scene.data.objects import Annotations, AnnotationSequence, BoxAnnotations


def test_space_change_preserves_time_and_shared_map(packed_scene):
    scene = packed_scene
    scene.global_origin = np.array([20.0, 30.0, 0.0, 1.0])
    scene.map = MapReference(
        "a" * 64, scope="full", has_elevation=True, global_origin=np.array([20.0, 33.0, 0.0, 1.0])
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


@pytest.mark.parametrize("mask", [[True, True, False, False], [False, False, True, True]])
@pytest.mark.parametrize("use_ego_pose", [False, True])
def test_fixed_tensor_origin_preserves_partially_masked_goal(mask, use_ego_pose):
    torch = pytest.importorskip("torch")
    x, y, yaw = 1.0, 2.0, 0.5
    c, s = np.cos(yaw), np.sin(yaw)
    pose = torch.tensor([[[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]])
    original = np.ma.array([[10.0, 5.0, 1.0, 0.0]], mask=[mask])
    scene = T4Scene(
        SceneMetadata("masked-goal"),
        np.array([0]),
        0,
        ego=EgoSequence(poses_3d=pose),
        goal_poses=original,
    )
    anchor = None if use_ego_pose else torch.tensor([x, y, yaw], dtype=torch.float64)
    local = scene.reanchor(anchor)
    goal = local.goal_poses
    assert np.ma.isMaskedArray(goal)
    np.testing.assert_array_equal(goal.mask, [mask])
    expected = np.array([9 * c + 3 * s, -9 * s + 3 * c, c, -s])
    np.testing.assert_allclose(goal.compressed(), expected[np.logical_not(mask)], atol=1e-12)
    np.testing.assert_array_equal(original.data, [[10.0, 5.0, 1.0, 0.0]])
    local.validate()


def test_differentiable_origin_cannot_drop_a_goal_mask():
    torch = pytest.importorskip("torch")
    scene = T4Scene(
        SceneMetadata("masked-goal"),
        np.array([0]),
        0,
        goal_poses=np.ma.array([[1.0, 2.0, 0.0, 0.0]], mask=[[False, False, True, True]]),
    )
    with pytest.raises(ValueError, match="requires a fixed origin"):
        scene.reanchor(torch.zeros(3, requires_grad=True))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_numpy_float64_fields_keep_precision_with_float32_tensor_origin(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    points = np.array([[86123.456789, 42000.123456, 1.0]], dtype=np.float64)
    scene = T4Scene(
        SceneMetadata("mixed-precision"),
        np.array([0]),
        0,
        annotations=AnnotationSequence.from_frames([Annotations(boxes=BoxAnnotations(points))]),
        goal_poses=np.array([[86123.456789, 42000.123456, 1.0, 0.0]], dtype=np.float64),
        global_origin=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64),
    )
    coordinates = (86100.0, 42000.0, 0.375)
    reference = scene.reanchor(coordinates)
    origin = torch.tensor(coordinates, device=device, dtype=torch.float32, requires_grad=True)
    result = scene.reanchor(origin)
    outputs = result.annotations.values.boxes.positions, result.goal_poses, result.global_origin
    expected = (
        reference.annotations.values.boxes.positions,
        reference.goal_poses,
        reference.global_origin,
    )
    for actual, array in zip(outputs, expected, strict=True):
        assert actual.dtype == torch.float64
        assert actual.device == origin.device and actual.requires_grad
        np.testing.assert_allclose(actual.detach().cpu(), array, rtol=0, atol=5e-11)
    outputs[0][0, 0].backward()
    c, s = np.cos(coordinates[2]), np.sin(coordinates[2])
    dx, dy = points[0, :2] - coordinates[:2]
    torch.testing.assert_close(origin.grad, origin.new_tensor([-c, -s, -s * dx + c * dy]))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_reanchor_model_data_uses_the_float64_geometry_transform(backend):
    origin = np.array([10_000_000, 10_000_000, 0.7], dtype=np.float32)
    c, s = np.cos(float(origin[2])), np.sin(float(origin[2]))
    point = np.array([10_000_010, 10_000_010, 0, 1], dtype=np.float64)
    goal = np.array([[*point[:2], 1, 0]], dtype=np.float64)
    if backend == "torch":
        torch = pytest.importorskip("torch")
        origin = torch.tensor(origin, requires_grad=True)
        point = torch.from_numpy(point)
        goal = torch.from_numpy(goal)

    scene = T4Scene(
        SceneMetadata("model-transform"),
        np.array([0]),
        0,
        goal_poses=goal,
        model_data={"point": point},
    )

    def transform(payload, old_to_new):
        return {"point": old_to_new @ payload["point"]}

    local = scene.reanchor(origin, reanchor_model_data=transform)
    goal_xy = local.goal_poses[0, :2]
    model_xy = local.model_data["point"][:2]
    if backend == "torch":
        assert model_xy.dtype == torch.float64 and model_xy.device == origin.device
        model_xy[0].backward()
        torch.testing.assert_close(origin.grad, origin.new_tensor([-c, -s, 10 * (c - s)]))
        goal_xy, model_xy = goal_xy.detach().cpu(), model_xy.detach().cpu()
    np.testing.assert_allclose(goal_xy, [10 * (c + s), 10 * (c - s)], rtol=0, atol=1e-8)
    np.testing.assert_allclose(model_xy, goal_xy, rtol=0, atol=1e-8)


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize(("dtype", "map_x"), [(np.uint32, 90), (np.int8, -100)])
def test_integer_map_displacement_matches_wire_round_trip(spatial, dtype, map_x):
    def registration(x):
        if spatial:
            pose = np.eye(4, dtype=dtype)
            pose[0, 3] = x
            return {"global_origin_3d": pose}
        return {"global_origin": np.array([x, 0, 1, 0], dtype=dtype)}

    scene = T4Scene(
        SceneMetadata("map"),
        np.array([0]),
        0,
        map=MapReference("a" * 64, scope="full", has_elevation=True, **registration(map_x)),
        **registration(100),
    )
    scene.validate()
    expected = np.eye(4)
    expected[0, 3] = map_x - 100
    np.testing.assert_array_equal(map_to_scene(scene), expected)
    np.testing.assert_array_equal(map_to_scene(T4Scene.from_proto(scene.to_proto())), expected)


def test_reanchor_with_unsigned_quarter_turn_registration():
    scene = T4Scene(
        SceneMetadata("map"),
        np.array([0]),
        0,
        global_origin=np.array([100, 0, 0, 1], dtype=np.uint32),
    )
    shifted = scene.reanchor((0.0, 1.0, 0.0))
    np.testing.assert_array_equal(shifted.global_origin, [99, 0, 0, 1])


@pytest.mark.parametrize("backend", ["numpy", "torch", "mixed"])
@pytest.mark.parametrize("x", [2**54, 2**63])
def test_map_displacement_between_adjacent_wide_integer_origins(backend, x):
    scene_origin = np.eye(4, dtype=np.uint64)
    scene_origin[0, 3] = x
    map_origin = np.eye(4, dtype=np.int64)
    map_origin[0, 3] = x - 1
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
        map=MapReference("a" * 64, scope="full", has_elevation=True, global_origin_3d=map_origin),
        global_origin_3d=scene_origin,
    )
    assert map_to_scene(scene)[0, 3] == -1


def test_reanchor_half_precision_numpy_goal_preserves_masks_and_unit_heading():
    goals = np.ma.array(
        [[2, 3, np.cos(0.3), np.sin(0.3)], [2, 3, 1, 0]],
        dtype=np.float16,
        mask=[[True, False, False, False], [False, False, False, True]],
    )
    scene = T4Scene(SceneMetadata("half"), np.array([0, 10]), 0, goal_poses=goals)
    local = scene.reanchor(np.array([0, 0, 0.7], dtype=np.float16))
    assert local.goal_poses.dtype in (np.float32, np.float64)
    restored = T4Scene.from_proto(local.to_proto())
    np.testing.assert_array_equal(
        restored.goal_poses.mask, [[True, True, False, False], [False, False, True, True]]
    )
    np.testing.assert_allclose(np.hypot(*restored.goal_poses[0, 2:]), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ("field_dtype", "origin_dtype", "autocast"),
    [
        ("float16", "float16", False),
        ("bfloat16", "bfloat16", False),
        ("float32", "float32", True),
        ("float32", "float16", True),
    ],
)
def test_reanchored_planar_goal_validates_under_low_precision(field_dtype, origin_dtype, autocast):
    torch = pytest.importorskip("torch")
    heading = 0.3
    goals = torch.tensor(
        [[1, 2, np.cos(heading), np.sin(heading)]],
        dtype=getattr(torch, field_dtype),
        requires_grad=True,
    )
    origin = torch.tensor([1, 2, np.pi / 4], dtype=getattr(torch, origin_dtype), requires_grad=True)
    scene = T4Scene(SceneMetadata("half"), np.array([0]), 0, goal_poses=goals)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        local = scene.reanchor(origin)

    assert local.goal_poses.dtype == torch.float32
    assert local.goal_poses.device == goals.device
    local.validate()
    restored = T4Scene.from_proto(local.to_proto())
    c, s = goals[0, 2:].detach().tolist()
    yaw = np.arctan2(s, c) - origin[2].item()
    np.testing.assert_allclose(
        restored.goal_poses[0], [0, 0, np.cos(yaw), np.sin(yaw)], rtol=0, atol=4e-7
    )
    local.goal_poses[0, 2].backward()
    assert torch.isfinite(goals.grad).all() and goals.grad[0, 2] != 0
    assert torch.isfinite(origin.grad).all() and origin.grad[2] != 0


def test_reanchor_leaves_materially_non_unit_planar_goals_invalid():
    goals = np.array([[0, 0, 0.5, 0.5]], dtype=np.float16)
    scene = T4Scene(SceneMetadata("invalid-goal"), np.array([0]), 0, goal_poses=goals)

    with pytest.raises(ValueError, match="unit cos/sin"):
        scene.reanchor((0, 0, 1)).to_proto()


@pytest.mark.parametrize("cosine", [1 - 2**-11, 1, 1 + 2**-10])
def test_reanchor_normalizes_exact_and_rounded_half_goals_consistently(cosine):
    torch = pytest.importorskip("torch")
    goals = torch.tensor([[0, 0, cosine, 0]], dtype=torch.float16, requires_grad=True)
    scene = T4Scene(SceneMetadata("half-gradient"), np.array([0]), 0, goal_poses=goals)
    local = scene.reanchor((0, 0, 0.7))
    local.goal_poses[0, 2].backward()

    assert goals.grad[0, 2] == 0
    assert goals.grad[0, 3] != 0


def test_reanchor_model_data_can_use_promoted_transform_with_half_values():
    torch = pytest.importorskip("torch")
    origin = torch.tensor([1, 2, 0], dtype=torch.float16)
    point = torch.tensor([1, 2, 0, 1], dtype=origin.dtype)
    scene = T4Scene(
        SceneMetadata("half-precision-callback"), np.array([0]), 0, model_data={"point": point}
    )
    local = scene.reanchor(
        origin,
        reanchor_model_data=lambda payload, matrix: {"point": matrix @ payload["point"].to(matrix)},
    )

    torch.testing.assert_close(
        local.model_data["point"], torch.tensor([0, 0, 0, 1], dtype=torch.float64)
    )


def test_reanchor_model_data_matrix_stays_finite_for_large_half_origin():
    torch = pytest.importorskip("torch")
    origin = torch.tensor([60000, 60000, np.pi / 4], dtype=torch.float16)
    point = torch.tensor([60000, 60000, 0, 1], dtype=torch.float32)
    scene = T4Scene(
        SceneMetadata("large-half-origin"),
        np.array([0]),
        0,
        goal_poses=torch.tensor([[60000, 60000, 1, 0]], dtype=torch.float32),
        model_data={"point": point},
    )
    local = scene.reanchor(
        origin,
        reanchor_model_data=lambda payload, matrix: {"point": matrix @ payload["point"].to(matrix)},
    )

    result = local.model_data["point"]
    assert result.dtype == torch.float64 and result.isfinite().all()
    torch.testing.assert_close(result[:2], local.goal_poses[0, :2].to(result), atol=0.01, rtol=0)
