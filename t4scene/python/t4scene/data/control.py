"""A trajectory follower's individual decisions and stored outputs for one Scene."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real

from .output import _OutputMetadata, read_outputs, validate_output_header
from .timestamps import as_int64

_REQUIRED = ("timestamp_ns", "steering_tire_angle_rad", "velocity_mps")
_OPTIONAL = ("acceleration_mps2", "steering_tire_rotation_rate_radps", "jerk_mps3")


@dataclass(slots=True)
class ControlOutput:
    """Targets on the input Scene's clock, in SI units and vehicle axes."""

    timestamp_ns: int
    steering_tire_angle_rad: float
    velocity_mps: float
    acceleration_mps2: float | None = None
    steering_tire_rotation_rate_radps: float | None = None
    jerk_mps3: float | None = None

    def validate(self) -> None:
        """Require finite targets and an int64 decision timestamp."""
        as_int64(self.timestamp_ns, "control timestamp_ns")
        for name in (*_REQUIRED[1:], *_OPTIONAL):
            value = getattr(self, name)
            if value is None and name in _OPTIONAL:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError(f"control {name} must be finite")

    def to_proto(self, *, validate=True):
        """Encode targets, preserving optional scalar presence."""
        from t4scene.protobuf import control_output_pb2

        if validate:
            self.validate()
        message = control_output_pb2.ControlOutput(
            timestamp_ns=int(self.timestamp_ns),
            steering_tire_angle_rad=float(self.steering_tire_angle_rad),
            velocity_mps=float(self.velocity_mps),
        )
        for name in _OPTIONAL:
            value = getattr(self, name)
            if value is not None:
                setattr(message, name, float(value))
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        """Decode a command with an explicit timestamp and both required targets."""
        for name in _REQUIRED:
            if not message.HasField(name):
                raise ValueError(f"control {name} must be present")
        value = cls(
            message.timestamp_ns,
            message.steering_tire_angle_rad,
            message.velocity_mps,
            *(getattr(message, name) if message.HasField(name) else None for name in _OPTIONAL),
        )
        if validate:
            value.validate()
        return value


@dataclass(slots=True)
class ControlOutputMetadata(_OutputMetadata):
    """Identify the input Scene and optionally the controller that produced the commands."""

    def to_proto(self):
        from t4scene.protobuf import control_outputs_pb2

        message = control_outputs_pb2.ControlOutputMetadata()
        self._write_identity(message)
        return message


@dataclass(slots=True)
class ControlOutputs:
    """One controller's decisions for a Scene, independent of the planning cadence."""

    meta: ControlOutputMetadata
    outputs: Sequence[ControlOutput] = field(default_factory=list)

    def validate(self) -> None:
        validate_output_header(self, ControlOutputMetadata, ControlOutput)
        for row in self.outputs:
            row.validate()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import control_outputs_pb2

        if validate:
            self.validate()
        return control_outputs_pb2.ControlOutputs(
            meta=self.meta.to_proto(),
            outputs=[row.to_proto(validate=False) for row in self.outputs],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True):
        return read_outputs(cls, message, ControlOutputMetadata, ControlOutput, validate=validate)
