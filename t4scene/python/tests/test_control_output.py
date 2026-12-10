"""Control targets preserve timestamps, signs and optional scalar presence."""

import numpy as np
import pytest

from t4scene import ControlOutput
from t4scene.protobuf import control_output_pb2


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
