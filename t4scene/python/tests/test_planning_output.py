"""Plan trajectories and their independent module timestamps."""

import numpy as np
import pytest

from t4scene import PlanningOutputMetadata, SceneMetadata, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene import PlanningOutput, PlanningOutputs
from t4scene.protobuf import common_pb2, planning_output_pb2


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
    return PlanningOutput(timestamp_ns, interval_ns, poses, scores)


def _plan_for(scene, poses, interval_ns, scores=None, *, turn_indicator=None):
    return PlanningOutput(
        scene.timestamps_ns[scene.current_index], interval_ns, poses, scores, turn_indicator
    )


def test_a_plan_is_keyed_to_the_scene_anchor_and_times_its_poses(scene):
    plan = _plan_for(scene, _poses(), interval_ns=100, scores=np.array([0.9, 0.1]))
    plan.validate()
    assert plan.timestamp_ns == 1_100
    # The anchor pose is not stored: the first pose is one interval later.
    assert plan.timestamps_ns().tolist() == [
        1_200,
        1_300,
        1_400,
        1_500,
    ]
    assert plan.timestamps_ns().dtype == np.int64


def test_plans_round_trip_with_the_scene_id(scene):
    first = _plan_for(scene, _poses(), 100, np.array([0.9, 0.1]))
    second = _plan(5_000, 250, _poses(1, 2).astype(np.float32))
    plans = PlanningOutputs(PlanningOutputMetadata("drive/0001"), outputs=[first, second])
    payload = plans.to_proto().SerializeToString()
    restored = PlanningOutputs.from_proto(planning_output_pb2.PlanningOutputs.FromString(payload))

    assert len(restored.outputs) == 2
    found = restored.outputs[0]
    assert (restored.meta.scene_id, found.timestamp_ns, found.interval_ns) == (
        "drive/0001",
        1_100,
        100,
    )
    np.testing.assert_array_equal(found.poses, first.poses)
    np.testing.assert_array_equal(found.scores, first.scores)
    # float32 poses widen without loss; an absent score column stays absent.
    assert restored.outputs[1].poses.dtype == np.float64 and restored.outputs[1].scores is None
    np.testing.assert_array_equal(restored.outputs[1].poses, second.poses)
    assert not restored.outputs[1].poses.flags.writeable
    single = PlanningOutput.from_proto(
        planning_output_pb2.PlanningOutput.FromString(first.to_proto().SerializeToString())
    )
    np.testing.assert_array_equal(single.poses, first.poses)


def test_a_plan_carries_a_turn_decision(scene):
    plan = _plan_for(scene, _poses(), 100)
    # No decision stays absent, which differs from DISABLED.
    assert PlanningOutput.from_proto(plan.to_proto()).turn_indicator is None

    plan = _plan_for(scene, _poses(), 100, turn_indicator=TurnIndicator.LEFT)
    restored = PlanningOutput.from_proto(
        planning_output_pb2.PlanningOutput.FromString(plan.to_proto().SerializeToString())
    )
    assert restored.turn_indicator is TurnIndicator.LEFT

    message = plan.to_proto()
    message.turn_indicator = 9
    with pytest.raises(ValueError, match="turn_indicator"):
        PlanningOutput.from_proto(message)
    assert PlanningOutput.from_proto(message, validate=False).turn_indicator == 9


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
        (dict(longitudinal_velocity_mps=np.zeros((2, 3))), "longitudinal_velocity_mps"),
        (dict(acceleration_mps2=np.zeros((1, 4))), "acceleration_mps2"),
        (dict(front_wheel_angle_rad=np.full((2, 4), np.inf)), "known and finite"),
        (dict(acceleration_mps2=np.ma.array(np.zeros((2, 4)), mask=True)), "known and finite"),
        (dict(scores=np.array([1.0])), "one value per candidate"),
        (dict(scores=np.array([1.0, np.inf])), "known and finite"),
    ],
)
def test_an_invalid_plan_is_refused_by_the_record_and_the_encoder(change, message):
    plan = _plan(1_100, 100, _poses(), np.array([0.9, 0.1]))
    for name, value in change.items():
        setattr(plan, name, value)
    with pytest.raises(ValueError, match=message):
        plan.validate()
    with pytest.raises(ValueError, match=message):
        plan.to_proto()


def test_the_decoder_checks_the_wire_and_one_plan_per_anchor():
    plan = _plan(1_100, 100, _poses())
    message = plan.to_proto()

    missing = planning_output_pb2.PlanningOutput()
    missing.CopyFrom(message)
    missing.ClearField("poses")
    with pytest.raises(ValueError, match="poses must be present"):
        PlanningOutput.from_proto(missing)

    narrow = planning_output_pb2.PlanningOutput()
    narrow.CopyFrom(message)
    narrow.poses.dtype = common_pb2.NumericArray.FLOAT32
    narrow.poses.data = np.zeros((2, 4, 3), dtype="<f4").tobytes()
    # The wire dtype and shape are checked even without semantic validation.
    with pytest.raises(ValueError, match="dtype float64"):
        PlanningOutput.from_proto(narrow, validate=False)

    unset = planning_output_pb2.PlanningOutput()
    unset.CopyFrom(message)
    unset.interval_ns = 0
    with pytest.raises(ValueError, match="interval_ns must be positive"):
        PlanningOutput.from_proto(unset)
    assert PlanningOutput.from_proto(unset, validate=False).interval_ns == 0

    twice = planning_output_pb2.PlanningOutputs(
        meta={"scene_id": "drive/0001"}, outputs=[message, message]
    )
    with pytest.raises(ValueError, match="duplicate PlanningOutput timestamp_ns"):
        PlanningOutputs.from_proto(twice)
    with pytest.raises(ValueError, match="duplicate PlanningOutput timestamp_ns"):
        PlanningOutputs(PlanningOutputMetadata("drive/0001"), outputs=[plan, plan]).to_proto()
    later = _plan(1_200, 100, _poses())
    PlanningOutputs(PlanningOutputMetadata("drive/0001"), outputs=[plan, later]).validate()


def test_a_tensor_plan_keeps_its_graph_and_encodes_a_detached_copy(scene):
    torch = pytest.importorskip("torch")
    poses = torch.tensor(_poses(), requires_grad=True)
    plan = _plan_for(scene, poses, 100, torch.tensor([0.9, 0.1], dtype=torch.float64))
    plan.acceleration_mps2 = poses[..., 0] * 2.0
    plan.validate()
    restored = PlanningOutput.from_proto(plan.to_proto())
    np.testing.assert_array_equal(restored.poses, poses.detach().numpy())
    np.testing.assert_array_equal(restored.acceleration_mps2, 2.0 * poses[..., 0].detach().numpy())
    plan.acceleration_mps2.sum().backward()
    torch.testing.assert_close(poses.grad[..., 0], torch.full_like(poses[..., 0], 2.0))
    assert plan.poses is poses and poses.requires_grad
    assert plan.timestamps_ns().tolist() == [
        1_200,
        1_300,
        1_400,
        1_500,
    ]


def test_plan_time_grid_uses_only_tensor_shape():
    torch = pytest.importorskip("torch")
    # A meta tensor has shape information and no storage to copy to the CPU.
    plan = _plan(-1, 2, torch.empty((2, 3, 3), device="meta"))
    assert plan.timestamps_ns().tolist() == [1, 3, 5]
    plan.timestamp_ns = (1 << 63) - 2
    with pytest.raises(ValueError, match="fit in int64"):
        plan.timestamps_ns()


def test_plan_reference_time_is_independent_of_scene_anchor(scene):
    output = _plan_for(scene, _poses(), 100)
    output.timestamp_ns = 0
    restored = PlanningOutput.from_proto(output.to_proto())
    assert restored.timestamp_ns == 0
    assert restored.timestamps_ns().tolist() == [
        100,
        200,
        300,
        400,
    ]
    output.timestamp_ns = (1 << 63) - 2
    with pytest.raises(ValueError, match="must fit in int64"):
        output.to_proto()


def test_the_decoder_requires_the_anchor_but_accepts_an_explicit_zero():
    message = _plan(0, 100, _poses()).to_proto()
    assert message.HasField("timestamp_ns")
    assert PlanningOutput.from_proto(message).timestamp_ns == 0
    message.ClearField("timestamp_ns")
    with pytest.raises(ValueError, match="timestamp_ns must be present"):
        PlanningOutput.from_proto(message)
    with pytest.raises(ValueError, match="timestamp_ns must be present"):
        PlanningOutputs.from_proto(
            planning_output_pb2.PlanningOutputs(meta={"scene_id": "drive/0001"}, outputs=[message]),
            validate=False,
        )


def test_a_torch_plan_is_copied_to_cpu_once_per_plan(scene, monkeypatch):
    torch = pytest.importorskip("torch")
    from t4scene.data import array_ops
    from t4scene.data import plan as outputs_module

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
    PlanningOutputs(PlanningOutputMetadata("drive/0001"), outputs=plans).to_proto()
    assert len(calls) == 2


def test_motion_is_optional_for_each_quantity_and_zero_is_not_absence():
    plan = PlanningOutput(
        0,
        100_000_000,
        _poses(2, 2),
        longitudinal_velocity_mps=np.array([[1.0, 0.0], [-1.0, -2.0]], dtype=np.float32),
        front_wheel_angle_rad=np.zeros((2, 2)),
    )
    restored = PlanningOutput.from_proto(plan.to_proto())
    np.testing.assert_array_equal(
        restored.longitudinal_velocity_mps, plan.longitudinal_velocity_mps
    )
    assert restored.longitudinal_velocity_mps.dtype == np.float64
    np.testing.assert_array_equal(restored.front_wheel_angle_rad, np.zeros((2, 2)))
    assert restored.acceleration_mps2 is None


def test_validation_accepts_independent_grids_and_checks_every_tensor_candidate():
    """Batched predictions may share timestamps, span grids and mix NumPy and Torch."""
    torch = pytest.importorskip("torch")
    poses = torch.tensor(_poses(), requires_grad=True)
    plans = [
        PlanningOutput(5, 10, _poses(1, 3)),
        PlanningOutput(5, 20, poses, front_wheel_angle_rad=torch.zeros(2, 4)),
    ]
    PlanningOutput.validate_batch([])
    PlanningOutput.validate_batch(plans)
    assert plans[1].poses is poses and poses.requires_grad
    plans[1].front_wheel_angle_rad[1, 0] = float("nan")
    with pytest.raises(ValueError, match="front_wheel_angle_rad"):
        PlanningOutput.validate_batch(plans)
    plans[1].front_wheel_angle_rad = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="one value per candidate and pose"):
        PlanningOutput.validate_batch(plans)


def test_plan_validation_preserves_half_precision_inputs_under_autocast():
    torch = pytest.importorskip("torch")
    poses = torch.zeros((1, 2, 3), dtype=torch.float16, requires_grad=True)
    plans = [_plan(1, 10, poses), _plan(2, 10, poses + 1, torch.ones(1, dtype=torch.bfloat16))]
    batch = PlanningOutputs(PlanningOutputMetadata("drive/0001"), plans)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        plans[0].validate()
        PlanningOutput.validate_batch(plans=plans)
        batch.validate()
        plans[1].acceleration_mps2 = torch.tensor([[0.0, float("inf")]])
        with pytest.raises(ValueError, match="acceleration_mps2"):
            batch.validate()
    assert plans[0].poses is poses and poses.requires_grad


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_batches_check_strided_targets_without_copying_fields_to_host(device, monkeypatch):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rows = torch.zeros((4, 2, 80, 6), device=device, requires_grad=True)
    plans = [
        PlanningOutput(
            i,
            10,
            row[..., :3],
            longitudinal_velocity_mps=row[..., 3],
            acceleration_mps2=row[..., 4],
            front_wheel_angle_rad=row[..., 5],
        )
        for i, row in enumerate(rows)
    ]
    batch = PlanningOutputs(PlanningOutputMetadata("drive/0001"), plans)

    def reject_copy(*args, **kwargs):
        pytest.fail("validation copied a tensor field to the host")

    monkeypatch.setattr(torch.Tensor, "cpu", reject_copy)
    PlanningOutput.validate_batch(plans)
    batch.validate()
    assert plans[-1].poses.device == rows.device and plans[-1].poses.requires_grad
    plans[-1].scores = torch.tensor([0.0, float("nan")], dtype=torch.float64, device=device)
    with pytest.raises(ValueError, match="plan scores"):
        batch.validate()
    plans[-1].scores = torch.tensor([0.0, 1e100], dtype=torch.float64, device=device)
    batch.validate()
    plans[0].scores = torch.tensor([1, 0])
    with pytest.raises(ValueError, match="plan scores must be floating point"):
        batch.validate()
