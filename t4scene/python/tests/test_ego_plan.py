"""A planner keys its trajectories to a Scene anchor and exchanges them on their own."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene import PlanningOutput, SceneOutput, T4SceneOutputs
from t4scene.protobuf import common_pb2, output_pb2
from t4scene.protobuf import t4_scene_pb2 as pb


@pytest.fixture
def scene():
    times = np.array([1_000, 1_100, 1_200], dtype=np.int64)
    return T4Scene(SceneMetadata("drive/0001"), times, current_index=1)


def _poses(candidates=2, count=4):
    poses = np.zeros((candidates, count, 3))
    poses[..., 0] = np.arange(1, count + 1)
    poses[1:, :, 1] = 0.5
    return poses


def _plan(timestamp_ns, interval_ns, poses, scores=None):
    return SceneOutput(timestamp_ns, planning_output=PlanningOutput(interval_ns, poses, scores))


def _plan_for(scene, poses, interval_ns, scores=None, *, turn_indicator=None):
    return SceneOutput.for_scene(
        scene, planning_output=PlanningOutput(interval_ns, poses, scores, turn_indicator)
    )


def test_a_plan_is_keyed_to_the_scene_anchor_and_times_its_poses(scene):
    plan = _plan_for(scene, _poses(), interval_ns=100, scores=np.array([0.9, 0.1]))
    plan.validate()
    assert plan.timestamp_ns == 1_100
    # The anchor pose is not stored: the first pose is one interval later.
    assert plan.planning_output.timestamps_ns(plan.timestamp_ns).tolist() == [
        1_200,
        1_300,
        1_400,
        1_500,
    ]
    assert plan.planning_output.timestamps_ns(plan.timestamp_ns).dtype == np.int64
    batch = T4SceneOutputs(scene.scene_metadata.scene_id, [plan])
    assert batch.find(scene) is plan
    # Slicing or reanchoring the Scene keeps its anchor, so the plan still applies.
    assert batch.find(scene.slice_time(1, 3)) is plan
    moved = T4Scene(SceneMetadata("drive/0001"), scene.timestamps_ns, current_index=2)
    other = T4Scene(SceneMetadata("drive/0002"), scene.timestamps_ns, current_index=1)
    assert batch.find(moved) is None and batch.find(other) is None


def test_plans_round_trip_and_find_the_plan_of_a_scene(scene):
    first = _plan_for(scene, _poses(), 100, np.array([0.9, 0.1]))
    second = _plan(5_000, 250, _poses(1, 2).astype(np.float32))
    plans = T4SceneOutputs("drive/0001", [first, second])
    payload = plans.to_proto().SerializeToString()
    restored = T4SceneOutputs.from_proto(output_pb2.T4SceneOutputs.FromString(payload))

    assert len(restored) == 2
    found = restored.find(scene)
    assert (restored.scene_id, found.timestamp_ns, found.planning_output.interval_ns) == (
        "drive/0001",
        1_100,
        100,
    )
    np.testing.assert_array_equal(found.planning_output.poses, first.planning_output.poses)
    np.testing.assert_array_equal(found.planning_output.scores, first.planning_output.scores)
    # float32 poses widen without loss; an absent score column stays absent.
    assert (
        restored.outputs[1].planning_output.poses.dtype == np.float64
        and restored.outputs[1].planning_output.scores is None
    )
    np.testing.assert_array_equal(
        restored.outputs[1].planning_output.poses, second.planning_output.poses
    )
    assert not restored.outputs[1].planning_output.poses.flags.writeable
    assert restored.find(T4Scene(SceneMetadata("unplanned"), scene.timestamps_ns, 0)) is None
    single = SceneOutput.from_proto(
        output_pb2.SceneOutput.FromString(first.to_proto().SerializeToString())
    )
    np.testing.assert_array_equal(single.planning_output.poses, first.planning_output.poses)


def test_a_plan_carries_a_turn_decision(scene):
    plan = _plan_for(scene, _poses(), 100)
    # No decision stays absent, which differs from DISABLED.
    assert SceneOutput.from_proto(plan.to_proto()).planning_output.turn_indicator is None

    plan = _plan_for(scene, _poses(), 100, turn_indicator=TurnIndicator.LEFT)
    restored = SceneOutput.from_proto(
        output_pb2.SceneOutput.FromString(plan.to_proto().SerializeToString())
    )
    assert restored.planning_output.turn_indicator is TurnIndicator.LEFT

    message = plan.to_proto()
    message.planning_output.turn_indicator = 9
    with pytest.raises(ValueError, match="turn_indicator"):
        SceneOutput.from_proto(message)
    assert SceneOutput.from_proto(message, validate=False).planning_output.turn_indicator == 9


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(turn_indicator=7), "turn_indicator"),
        (dict(turn_indicator=True), "turn_indicator"),
        (dict(interval_ns=0), "interval_ns must be positive"),
        (dict(interval_ns=0.1), "interval_ns must be an integer"),
        (dict(timestamp_ns=True), "timestamp_ns must be an integer"),
        (dict(timestamp_ns=(1 << 63) - 300), "must fit in int64"),
        (dict(poses=np.zeros((2, 4, 2))), r"\[K,N,3\]"),
        (dict(poses=np.zeros((0, 4, 3))), r"\[K,N,3\]"),
        (dict(poses=np.zeros((2, 0, 3))), r"\[K,N,3\]"),
        (dict(poses=np.zeros((4, 3))), r"\[K,N,3\]"),
        (dict(poses=np.zeros((2, 4, 3), dtype=np.int64)), "floating point"),
        (dict(poses=np.full((2, 4, 3), np.nan)), "known and finite"),
        (dict(poses=np.ma.array(np.zeros((2, 4, 3)), mask=True)), "known and finite"),
        (dict(scores=np.array([1.0])), "one value per candidate"),
        (dict(scores=np.array([1.0, np.inf])), "known and finite"),
    ],
)
def test_an_invalid_plan_is_refused_by_the_record_and_the_encoder(change, message):
    plan = _plan(1_100, 100, _poses(), np.array([0.9, 0.1]))
    for name, value in change.items():
        setattr(plan if name in ("scene_id", "timestamp_ns") else plan.planning_output, name, value)
    with pytest.raises(ValueError, match=message):
        plan.validate()
    with pytest.raises(ValueError, match=message):
        plan.to_proto()


def test_the_decoder_checks_the_wire_and_one_plan_per_anchor():
    plan = _plan(1_100, 100, _poses())
    message = plan.to_proto()

    missing = output_pb2.SceneOutput()
    missing.CopyFrom(message)
    missing.planning_output.ClearField("poses")
    with pytest.raises(ValueError, match="poses must be present"):
        SceneOutput.from_proto(missing)

    narrow = output_pb2.SceneOutput()
    narrow.CopyFrom(message)
    narrow.planning_output.poses.dtype = common_pb2.NumericArray.FLOAT32
    narrow.planning_output.poses.data = np.zeros((2, 4, 3), dtype="<f4").tobytes()
    # The wire dtype and shape are checked even without semantic validation.
    with pytest.raises(ValueError, match="dtype float64"):
        SceneOutput.from_proto(narrow, validate=False)

    unset = output_pb2.SceneOutput()
    unset.CopyFrom(message)
    unset.planning_output.interval_ns = 0
    with pytest.raises(ValueError, match="interval_ns must be positive"):
        SceneOutput.from_proto(unset)
    assert SceneOutput.from_proto(unset, validate=False).planning_output.interval_ns == 0

    twice = output_pb2.T4SceneOutputs(scene_id="drive/0001", outputs=[message, message])
    with pytest.raises(ValueError, match="one output per Scene anchor"):
        T4SceneOutputs.from_proto(twice)
    with pytest.raises(ValueError, match="one output per Scene anchor"):
        T4SceneOutputs("drive/0001", [plan, plan]).to_proto()
    later = _plan(1_200, 100, _poses())
    T4SceneOutputs("drive/0001", [plan, later]).validate()


def test_a_tensor_plan_keeps_its_graph_and_encodes_a_detached_copy(scene):
    torch = pytest.importorskip("torch")
    poses = torch.tensor(_poses(), requires_grad=True)
    plan = _plan_for(scene, poses, 100, torch.tensor([0.9, 0.1], dtype=torch.float64))
    plan.validate()
    restored = SceneOutput.from_proto(plan.to_proto())
    np.testing.assert_array_equal(restored.planning_output.poses, poses.detach().numpy())
    assert plan.planning_output.poses is poses and poses.requires_grad
    assert plan.planning_output.timestamps_ns(plan.timestamp_ns).tolist() == [
        1_200,
        1_300,
        1_400,
        1_500,
    ]


def test_plan_reference_time_is_independent_of_scene_anchor(scene):
    output = _plan_for(scene, _poses(), 100)
    output.planning_output.timestamp_ns = 0
    restored = SceneOutput.from_proto(output.to_proto())
    assert restored.timestamp_ns == int(scene.timestamps_ns[scene.current_index])
    assert restored.planning_output.timestamps_ns(restored.timestamp_ns).tolist() == [
        100,
        200,
        300,
        400,
    ]
    output.planning_output.timestamp_ns = (1 << 63) - 2
    with pytest.raises(ValueError, match="must fit in int64"):
        output.to_proto()


def test_the_decoder_requires_the_anchor_but_accepts_an_explicit_zero():
    message = _plan(0, 100, _poses()).to_proto()
    assert message.HasField("timestamp_ns")
    assert SceneOutput.from_proto(message).timestamp_ns == 0
    message.ClearField("timestamp_ns")
    with pytest.raises(ValueError, match="timestamp_ns must be present"):
        SceneOutput.from_proto(message)
    with pytest.raises(ValueError, match="timestamp_ns must be present"):
        T4SceneOutputs.from_proto(
            output_pb2.T4SceneOutputs(scene_id="drive/0001", outputs=[message]), validate=False
        )


def test_duplicate_anchors_are_rejected_and_lookup_uses_scene_identity(scene):
    first = _plan_for(scene, _poses(), 100)
    second = _plan_for(scene, _poses(), 100)
    with pytest.raises(ValueError, match="one output per Scene anchor"):
        T4SceneOutputs("drive/0001", [first, second]).validate()
    assert T4SceneOutputs("other-scene", [second]).find(scene) is None
    assert T4SceneOutputs("drive/0001", [second]).find(scene) is second


def test_a_torch_plan_is_copied_to_cpu_once_per_plan(scene, monkeypatch):
    torch = pytest.importorskip("torch")
    from t4scene.data import array_ops
    from t4scene.data import output as outputs_module

    calls = []
    original = array_ops.to_numpy

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(array_ops, "to_numpy", counting)
    monkeypatch.setattr(outputs_module, "to_numpy", counting)
    plans = [
        _plan_for(scene, torch.tensor(_poses()), 100),
        _plan(5, 100, torch.tensor(_poses())),
    ]
    T4SceneOutputs("drive/0001", plans).to_proto()
    assert len(calls) == 2
