"""A trajectory follower's targets for one control decision."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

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
