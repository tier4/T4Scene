"""Control targets preserve timestamps, signs and optional scalar presence."""

import numpy as np
import pytest

from t4scene import ControlOutput, ControlOutputMetadata, ControlOutputs, OutputProducer
from t4scene.protobuf import control_output_pb2, control_outputs_pb2


def test_control_targets_keep_absence_distinct_from_zero():
    command = ControlOutput(np.int64(0), -0.25, -3.0, acceleration_mps2=0.0)
    wire = control_output_pb2.ControlOutput.FromString(command.to_proto().SerializeToString())
    assert ControlOutput.from_proto(wire) == command
    assert wire.HasField("timestamp_ns")
    assert wire.HasField("acceleration_mps2")
    assert not wire.HasField("steering_tire_rotation_rate_radps")


@pytest.mark.parametrize("field", ["timestamp_ns", "steering_tire_angle_rad", "velocity_mps"])
def test_control_targets_require_explicit_core_fields(field):
    wire = ControlOutput(0, 0.0, 0.0).to_proto()
    wire.ClearField(field)
    with pytest.raises(ValueError, match=field):
        ControlOutput.from_proto(wire)


def test_control_targets_refuse_nonfinite_commands():
    with pytest.raises(ValueError, match="acceleration_mps2"):
        ControlOutput(0, 0.0, 1.0, acceleration_mps2=float("nan")).to_proto()
    wire = ControlOutput(0, 0.0, 1.0).to_proto()
    wire.steering_tire_angle_rad = float("inf")
    with pytest.raises(ValueError, match="steering_tire_angle_rad"):
        ControlOutput.from_proto(wire)


def test_empty_control_batch_still_identifies_its_scene():
    batch = ControlOutputs(ControlOutputMetadata("scene-1"))
    wire = control_outputs_pb2.ControlOutputs.FromString(batch.to_proto().SerializeToString())
    assert not wire.meta.HasField("producer")
    assert ControlOutputs.from_proto(wire) == batch
    with pytest.raises(ValueError, match="meta"):
        ControlOutputs.from_proto(control_outputs_pb2.ControlOutputs())


def test_control_batch_checks_identity_and_unique_decisions_on_write():
    decision = ControlOutput(0, 0.0, 1.0)
    batch = ControlOutputs(ControlOutputMetadata("scene-1"), [decision, decision])
    with pytest.raises(ValueError, match="duplicate"):
        batch.to_proto()
    batch.outputs = [decision]
    batch.meta.producer = OutputProducer("controller", "")
    with pytest.raises(ValueError, match="producer"):
        batch.to_proto()
    batch.meta = ControlOutputMetadata("")
    with pytest.raises(ValueError, match="scene_id"):
        batch.to_proto()


def test_control_batch_decode_preserves_producer_and_defers_duplicate_check_when_requested():
    meta = ControlOutputMetadata("scene-1", OutputProducer("controller", "r1"))
    command = ControlOutput(0, 0.0, 1.0, jerk_mps3=0.0)
    repeated = ControlOutputs(meta, [command, command])
    message = repeated.to_proto(validate=False)
    with pytest.raises(ValueError, match="duplicate ControlOutput timestamp_ns"):
        ControlOutputs.from_proto(message)
    assert ControlOutputs.from_proto(message, validate=False) == repeated
