"""A planner keys its trajectories to a Scene anchor and exchanges them on their own."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene.data.plan import EgoPlan, EgoPlans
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


def test_a_plan_is_keyed_to_the_scene_anchor_and_times_its_poses(scene):
    plan = EgoPlan.for_scene(scene, _poses(), interval_ns=100, scores=np.array([0.9, 0.1]))
    plan.validate()
    assert (plan.scene_id, plan.timestamp_ns) == ("drive/0001", 1_100)
    # The anchor pose is not stored: the first pose is one interval later.
    assert plan.timestamps_ns.tolist() == [1_200, 1_300, 1_400, 1_500]
    assert plan.timestamps_ns.dtype == np.int64
    assert plan.is_for(scene)
    # Slicing or reanchoring the Scene keeps its anchor, so the plan still applies.
    assert plan.is_for(scene.slice_time(1, 3))
    moved = T4Scene(SceneMetadata("drive/0001"), scene.timestamps_ns, current_index=2)
    other = T4Scene(SceneMetadata("drive/0002"), scene.timestamps_ns, current_index=1)
    assert not plan.is_for(moved) and not plan.is_for(other)


def test_plans_round_trip_and_find_the_plan_of_a_scene(scene):
    first = EgoPlan.for_scene(scene, _poses(), 100, np.array([0.9, 0.1]))
    second = EgoPlan("drive/0002", 5_000, 250, _poses(1, 2).astype(np.float32))
    plans = EgoPlans([first, second], producer="planner 1.2")
    payload = plans.to_proto().SerializeToString()
    restored = EgoPlans.from_proto(pb.EgoPlans.FromString(payload))

    assert restored.producer == "planner 1.2" and len(restored) == 2
    found = restored.find(scene)
    assert (found.scene_id, found.timestamp_ns, found.interval_ns) == ("drive/0001", 1_100, 100)
    np.testing.assert_array_equal(found.poses, first.poses)
    np.testing.assert_array_equal(found.scores, first.scores)
    # float32 poses widen without loss; an absent score column stays absent.
    assert restored.plans[1].poses.dtype == np.float64 and restored.plans[1].scores is None
    np.testing.assert_array_equal(restored.plans[1].poses, second.poses)
    assert not restored.plans[1].poses.flags.writeable
    assert restored.find(T4Scene(SceneMetadata("unplanned"), scene.timestamps_ns, 0)) is None
    # A set without a producer keeps it absent, distinct from an empty name.
    assert EgoPlans.from_proto(EgoPlans([first]).to_proto()).producer is None
    assert EgoPlans.from_proto(EgoPlans([first], "").to_proto()).producer == ""

    single = EgoPlan.from_proto(pb.EgoPlan.FromString(first.to_proto().SerializeToString()))
    np.testing.assert_array_equal(single.poses, first.poses)


def test_a_plan_carries_a_turn_decision_and_its_planned_motion(scene):
    plan = EgoPlan.for_scene(scene, _poses(), 100)
    restored = EgoPlan.from_proto(plan.to_proto())
    # No decision and no motion stay absent: not DISABLED, not zero speed.
    assert restored.turn_indicator is None
    assert restored.velocities is None and restored.accelerations is None

    velocities = np.zeros((2, 4, 2))
    velocities[..., 0] = 10.0
    plan = EgoPlan.for_scene(
        scene,
        _poses(),
        100,
        turn_indicator=TurnIndicator.LEFT,
        velocities=velocities,
        accelerations=np.full((2, 4, 2), -0.5, dtype=np.float32),
    )
    restored = EgoPlan.from_proto(pb.EgoPlan.FromString(plan.to_proto().SerializeToString()))
    assert restored.turn_indicator is TurnIndicator.LEFT
    np.testing.assert_array_equal(restored.velocities, velocities)
    np.testing.assert_array_equal(restored.accelerations, np.full((2, 4, 2), -0.5))
    assert restored.accelerations.dtype == np.float64

    message = plan.to_proto()
    message.turn_indicator = 9
    with pytest.raises(ValueError, match="turn_indicator"):
        EgoPlan.from_proto(message)
    assert EgoPlan.from_proto(message, validate=False).turn_indicator == 9


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(scene_id=""), "scene_id"),
        (dict(turn_indicator=7), "turn_indicator"),
        (dict(turn_indicator=True), "turn_indicator"),
        (dict(velocities=np.zeros((2, 4, 3))), r"velocities must have shape \[K,N,2\]"),
        (dict(velocities=np.zeros((2, 3, 2))), r"velocities must have shape \[K,N,2\]"),
        (dict(accelerations=np.zeros((1, 4, 2))), r"accelerations must have shape \[K,N,2\]"),
        (dict(accelerations=np.full((2, 4, 2), np.inf)), "accelerations must be known and finite"),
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
    plan = EgoPlan("drive/0001", 1_100, 100, _poses(), np.array([0.9, 0.1]))
    for name, value in change.items():
        setattr(plan, name, value)
    with pytest.raises(ValueError, match=message):
        plan.validate()
    with pytest.raises(ValueError, match=message):
        plan.to_proto()


def test_the_decoder_checks_the_wire_and_one_plan_per_anchor():
    plan = EgoPlan("drive/0001", 1_100, 100, _poses())
    message = plan.to_proto()

    missing = pb.EgoPlan()
    missing.CopyFrom(message)
    missing.ClearField("poses")
    with pytest.raises(ValueError, match="poses must be present"):
        EgoPlan.from_proto(missing)

    narrow = pb.EgoPlan()
    narrow.CopyFrom(message)
    narrow.poses.dtype = pb.NumericArray.FLOAT32
    narrow.poses.data = np.zeros((2, 4, 3), dtype="<f4").tobytes()
    # The wire dtype and shape are checked even without semantic validation.
    with pytest.raises(ValueError, match="dtype float64"):
        EgoPlan.from_proto(narrow, validate=False)

    unset = pb.EgoPlan()
    unset.CopyFrom(message)
    unset.interval_ns = 0
    with pytest.raises(ValueError, match="interval_ns must be positive"):
        EgoPlan.from_proto(unset)
    assert EgoPlan.from_proto(unset, validate=False).interval_ns == 0

    twice = pb.EgoPlans(plans=[message, message])
    with pytest.raises(ValueError, match="one plan per Scene anchor"):
        EgoPlans.from_proto(twice)
    with pytest.raises(ValueError, match="one plan per Scene anchor"):
        EgoPlans([plan, plan]).to_proto()
    later = EgoPlan("drive/0001", 1_200, 100, _poses())
    EgoPlans([plan, later]).validate()


def test_a_tensor_plan_keeps_its_graph_and_encodes_a_detached_copy(scene):
    torch = pytest.importorskip("torch")
    poses = torch.tensor(_poses(), requires_grad=True)
    plan = EgoPlan.for_scene(scene, poses, 100, torch.tensor([0.9, 0.1], dtype=torch.float64))
    plan.validate()
    restored = EgoPlan.from_proto(plan.to_proto())
    np.testing.assert_array_equal(restored.poses, poses.detach().numpy())
    assert plan.poses is poses and poses.requires_grad
    assert plan.timestamps_ns.tolist() == [1_200, 1_300, 1_400, 1_500]
