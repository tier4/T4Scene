import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData, MapReference, map_to_scene, traffic_light_group_ids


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
