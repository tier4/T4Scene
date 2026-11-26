"""Compare both installed adapter backends with the pre-migration model inputs."""

from importlib import import_module
from os import environ
from pathlib import Path

import numpy as np
import pytest
from scene_cases import CASE_NAMES, STEP_NS, make_scene
from t4scene.protobuf import MapResourceStore

FIXTURES = Path(__file__).parent / "fixtures"
DISCRETE = {
    "agent_label",
    "lane_types",
    "lane_traffic_light_past",
    "lane_traffic_light_future",
    "turn_indicators",
}


@pytest.fixture(scope="module")
def torch_adapter():
    pytest.importorskip("torch")
    return import_module("t4scene_ml_planner")


@pytest.fixture(scope="module")
def native_adapter():
    if environ.get("T4SCENE_REQUIRE_NATIVE") == "1":
        return import_module("_t4scene_ml_planner_native")
    return pytest.importorskip("_t4scene_ml_planner_native")


@pytest.fixture(scope="module", params=CASE_NAMES)
def scene(request):
    return make_scene(request.param)


@pytest.fixture(scope="module")
def oracle(scene):
    with np.load(FIXTURES / f"{scene.scene_metadata.scene_id}.npz", allow_pickle=False) as archive:
        return dict(archive)


def encode(scene):
    store = MapResourceStore()
    resource = store.export_map(scene.map)
    return resource, scene.to_proto(map_resources=store)


@pytest.fixture(scope="module")
def proto_input(scene):
    return encode(scene)


@pytest.fixture(scope="module")
def exchanged_scene(proto_input, scene):
    # In-memory and serialized Lanelet2 maps can use different native centerline
    # orientation conventions. Give both backends the same authored geometry.
    resource, payload = proto_input
    store = MapResourceStore()
    store.register(resource)
    return type(scene).from_proto(payload, map_resources=store)


@pytest.fixture(scope="module")
def map_context(exchanged_scene, torch_adapter):
    return torch_adapter.prepare_map(exchanged_scene.map)


@pytest.fixture(scope="module")
def native_input(proto_input, native_adapter):
    resource, payload = proto_input
    return native_adapter.SceneInputBuilder(
        resource.SerializeToString()
    ), payload.SerializeToString()


def numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def check_output(tensors, ids, ego_to_map, oracle, mode, normalized):
    prefix = f"{mode}_{'normalized' if normalized else 'raw'}/"
    expected = {
        key.removeprefix(prefix): val for key, val in oracle.items() if key.startswith(prefix)
    }
    assert list(ids) == expected.pop("selected_track_ids").tolist()
    np.testing.assert_allclose(numpy(ego_to_map), expected.pop("ego_to_map"), rtol=1e-8, atol=1e-8)
    assert tensors.keys() == expected.keys()
    for name, ref in expected.items():
        actual = numpy(tensors[name])
        assert actual.shape == ref.shape, name
        assert actual.dtype == ref.dtype == np.float32, name
        assert np.isfinite(actual).all(), name
        if name in DISCRETE:
            np.testing.assert_array_equal(actual, ref, err_msg=name)
        else:
            np.testing.assert_allclose(actual, ref, atol=2e-5, rtol=2e-6, err_msg=name)


@pytest.mark.parametrize("mode", ["infer", "recorded"])
@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_python_matches_pre_migration_adapter(
    torch_adapter, exchanged_scene, map_context, oracle, mode, normalized, backend
):
    result = torch_adapter.build_inputs(
        exchanged_scene,
        map_context=map_context,
        traffic_light_future=mode,
        traffic_light_timeout_s=0.2,
        normalize=normalized,
        backend=backend,
    )
    check_output(
        result.tensors, result.selected_track_ids, result.ego_to_map, oracle, mode, normalized
    )


@pytest.mark.parametrize("mode", ["infer", "recorded"])
@pytest.mark.parametrize("normalized", [False, True])
def test_migrated_native_matches_pre_migration_adapter(
    native_adapter, native_input, oracle, mode, normalized
):
    builder, payload = native_input
    result = builder.build(
        payload, getattr(native_adapter.TrafficLightFuture, mode.upper()), 0.2, normalized
    )
    check_output(
        result["tensors"],
        result["selected_track_ids"],
        result["ego_to_map"],
        oracle,
        mode,
        normalized,
    )


def test_masks_routes_and_signal_semantics(torch_adapter):
    scene = make_scene("urban")
    inferred = torch_adapter.build_inputs(scene, normalize=False)
    recorded = torch_adapter.build_inputs(scene, traffic_light_future="recorded", normalize=False)
    tensors = inferred.tensors
    assert tuple(inferred.selected_track_ids) == (
        "walker",
        "z-first-at-tie",
        "a-second-at-tie",
        "crossing",
        "through",
    )
    np.testing.assert_allclose(numpy(tensors["agent_shape"][0]), [0.67, 0.67])
    np.testing.assert_array_equal(numpy(tensors["ego_agent_past"][5]), [0, 0, 1, 0, 0, 0, 0])
    assert numpy(tensors["ego_agent_past"][6, -1]) == 0  # Below the moving-speed threshold.
    crossing = numpy(tensors["neighbor_agents_past"][3])
    assert not crossing[:7].any()
    # Scene row 17 shares its measurement time with row 12, so row 12 wins.
    # The first distinct observation here is carried by row 24, measured at row 13.
    np.testing.assert_allclose(crossing[7, :2], [1.5, -4])
    np.testing.assert_allclose(numpy(tensors["neighbor_agents_past"][4, 28, :2]), [7, 2])
    # A -> B -> A was already resolved by Scene generation: use the anchor route,
    # not the route whose original message timestamp is newest.
    assert 1.1 < numpy(tensors["route_waypoints"][0, 1]) < 1.3
    assert numpy(tensors["route_waypoints"][7, 0]) > 30
    assert not numpy(tensors["route_waypoints"][-1]).any()
    past = numpy(tensors["lane_traffic_light_past"][0])
    np.testing.assert_array_equal(past[:4].argmax(-1), [0, 0, 3, 3])
    future = numpy(tensors["lane_traffic_light_future"][0])
    assert future[3, 1] == 1  # Inference preserves the ongoing amber phase.
    assert numpy(recorded.tensors["lane_traffic_light_future"][0, 3, 2]) == 1
    without_future = torch_adapter.build_inputs(
        scene.slice_time(0, scene.current_index + 1), normalize=False
    )
    for name, values in tensors.items():
        np.testing.assert_array_equal(numpy(without_future.tensors[name]), numpy(values))


def test_cached_map_uses_per_scene_registration(torch_adapter):
    first = make_scene("urban")
    registered = make_scene("registered_urban")
    # Reuse the same geometry and cached preprocessing, but not the Scene registration.
    registered.map = first.map
    cached = torch_adapter.prepare_map(first.map)
    one = torch_adapter.build_inputs(first, map_context=cached, normalize=False)
    two = torch_adapter.build_inputs(registered, map_context=cached, normalize=False)
    assert list(one.selected_track_ids) == list(two.selected_track_ids)
    for name in one.tensors:
        np.testing.assert_allclose(numpy(one.tensors[name]), numpy(two.tensors[name]), atol=2e-5)


def test_packed_native_validation(native_adapter):
    resource, payload = encode(make_scene("urban"))
    builder = native_adapter.SceneInputBuilder(resource.SerializeToString())
    expected = builder.build(payload.SerializeToString())
    boxes = payload.annotations.values.boxes
    for name in ("positions", "labels"):
        array = getattr(boxes, name)
        array.mask = bytes(int(np.prod(array.shape)))
    actual = builder.build(payload.SerializeToString())
    assert actual["selected_track_ids"] == expected["selected_track_ids"]
    for name, values in expected["tensors"].items():
        np.testing.assert_array_equal(actual["tensors"][name], values)

    boxes.positions.mask = b"\x02" + boxes.positions.mask[1:]
    with pytest.raises(ValueError, match="invalid mask"):
        builder.build(payload.SerializeToString())
    boxes.positions.mask = bytes(len(boxes.positions.mask))

    # Non-batch clocks cannot be inferred from the model's per-group history.
    element_times = payload.traffic_lights.values.element_timestamps_ns
    stamps = np.frombuffer(element_times.data, dtype="<i8").copy()
    stamps[0] -= STEP_NS
    element_times.data = stamps.tobytes()
    with pytest.raises(ValueError, match="batch time"):
        builder.build(payload.SerializeToString())


def test_native_registration_is_required_and_digest_checked(native_adapter):
    resource, payload = encode(make_scene("urban"))
    builder = native_adapter.SceneInputBuilder(resource.SerializeToString())
    payload.ClearField("map")
    with pytest.raises(ValueError, match="does not reference"):
        builder.build(payload.SerializeToString())
    resource.data += b" "
    with pytest.raises(ValueError, match="hash|digest"):
        native_adapter.SceneInputBuilder(resource.SerializeToString())
