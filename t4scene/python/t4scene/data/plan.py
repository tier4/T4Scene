"""A planner's output: candidate ego trajectories from a trajectory reference time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

from .output import _OutputMetadata, validate_output_keys

import numpy as np

from .array_ops import Array, array_mask, is_tensor, contains_tensor, to_numpy
from .ego import TurnIndicator
from .timestamps import as_int64

if TYPE_CHECKING:
    import torch

_INT64_MAX = (1 << 63) - 1


def _known_finite(value, name, tensors):
    if is_tensor(value):
        if not value.is_floating_point():
            raise ValueError(f"{name} must be floating point")
        tensors.setdefault(value.device, []).append((name, value.detach()))
        return value
    values = np.asarray(value)
    if values.dtype.kind != "f":
        raise ValueError(f"{name} must be floating point")
    if array_mask(value).any() or not np.isfinite(values).all():
        raise ValueError(f"{name} must be known and finite")
    return values


@dataclass(slots=True)
class PlanningOutput:
    """Candidate ego trajectories in the vehicle axes at the plan reference time."""

    timestamp_ns: int
    interval_ns: int
    poses: Array
    scores: Array | None = None
    # A lenient decoder preserves unknown wire values until validate() is called.
    turn_indicator: TurnIndicator | int | None = None
    longitudinal_velocity_mps: Array | None = None
    acceleration_mps2: Array | None = None
    front_wheel_angle_rad: Array | None = None

    def _validate_time_grid(self) -> None:
        timestamp_ns = as_int64(self.timestamp_ns, "plan timestamp_ns")
        interval_ns = as_int64(self.interval_ns, "plan interval_ns")
        if interval_ns <= 0:
            raise ValueError("plan interval_ns must be positive")
        shape = np.shape(self.poses)
        if len(shape) != 3 or shape[2] != 3 or 0 in shape:
            raise ValueError("plan poses must have shape [K,N,3] with K >= 1 and N >= 1")
        if timestamp_ns + shape[1] * interval_ns > _INT64_MAX:
            raise ValueError("plan pose times must fit in int64")

    def validate(self) -> None:
        self.validate_batch((self,))

    @staticmethod
    def validate_batch(plans: Sequence[PlanningOutput]) -> None:
        """Validate independent predictions, reducing tensor checks once per device."""
        tensors: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}
        for plan in plans:
            plan._validate_fields(tensors)
        for fields in tensors.values():
            import torch

            values = torch.cat([v.reshape(-1) for _, v in fields])
            if not torch.isfinite(values).all():
                for name, value in fields:
                    if not torch.isfinite(value).all():
                        raise ValueError(f"{name} must be known and finite")

    def _validate_fields(self, tensors) -> None:
        self._validate_time_grid()
        if self.turn_indicator is not None and (
            isinstance(self.turn_indicator, (bool, np.bool_))
            or not isinstance(self.turn_indicator, (int, np.integer))
            or self.turn_indicator not in list(TurnIndicator)
        ):
            raise ValueError("plan turn_indicator must be a public TurnIndicator value")
        poses = _known_finite(self.poses, "plan poses", tensors)
        if self.scores is not None:
            scores = _known_finite(self.scores, "plan scores", tensors)
            if scores.shape != poses.shape[:1]:
                raise ValueError("plan scores must have one value per candidate")

        for name in ("longitudinal_velocity_mps", "acceleration_mps2", "front_wheel_angle_rad"):
            value = getattr(self, name)
            if value is not None and _known_finite(value, name, tensors).shape != poses.shape[:2]:
                raise ValueError(f"plan {name} must have one value per candidate and pose")

    def timestamps_ns(self) -> np.ndarray:
        """Recording-clock times of poses, starting one interval after the plan reference time."""
        self._validate_time_grid()
        steps = np.arange(1, self.poses.shape[1] + 1, dtype=np.int64)
        return np.int64(self.timestamp_ns) + steps * np.int64(self.interval_ns)

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import planning_output_pb2
        from t4scene.protobuf.plans import write_planning

        value = to_numpy(self, detach=True, copy_arrays=False) if contains_tensor(self) else self
        if validate:
            value.validate()
        message = planning_output_pb2.PlanningOutput()
        write_planning(value, message)
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        from t4scene.protobuf.plans import read_planning

        value = read_planning(message)
        if validate:
            value.validate()
        return value


@dataclass(slots=True)
class PlanningOutputMetadata(_OutputMetadata):
    def to_proto(self):
        from t4scene.protobuf import planning_output_pb2

        msg = planning_output_pb2.PlanningOutputMetadata()
        self._write_identity(msg)
        return msg

    @classmethod
    def from_proto(cls, msg):
        return cls(msg.scene_id, cls._read_producer(msg))


@dataclass(slots=True)
class PlanningOutputs:
    """Module outputs for one input Scene."""

    meta: PlanningOutputMetadata
    outputs: Sequence[PlanningOutput] = field(default_factory=list)

    def _validate_header(self):
        validate_output_keys(self.outputs, PlanningOutput)
        if not isinstance(self.meta, PlanningOutputMetadata):
            raise ValueError("expected PlanningOutputMetadata")
        self.meta.validate()

    def validate(self):
        self._validate_header()
        PlanningOutput.validate_batch(self.outputs)

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import planning_output_pb2

        if validate:
            self._validate_header()
        return planning_output_pb2.PlanningOutputs(
            meta=self.meta.to_proto(),
            outputs=[row.to_proto(validate=validate) for row in self.outputs],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True):
        if not message.HasField("meta"):
            raise ValueError("output meta is required")
        batch = cls(
            PlanningOutputMetadata.from_proto(message.meta),
            [PlanningOutput.from_proto(row, validate=False) for row in message.outputs],
        )
        if validate:
            batch.validate()
        return batch
