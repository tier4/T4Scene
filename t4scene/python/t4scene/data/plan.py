"""A planner's output: candidate ego trajectories from a trajectory reference time."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .output import OutputMetadata, check_scene_digest, validate_output_keys

import numpy as np

from .array_ops import Array, array_mask, validate_snapshot, contains_tensor, to_numpy
from .ego import TurnIndicator
from .timestamps import as_int64

_INT64_MAX = (1 << 63) - 1


def _known_finite(value, name: str) -> np.ndarray:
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
    turn_indicator: TurnIndicator | None = None

    @validate_snapshot
    def validate(self) -> None:
        timestamp_ns = as_int64(self.timestamp_ns, "plan timestamp_ns")
        if self.turn_indicator is not None and (
            isinstance(self.turn_indicator, (bool, np.bool_))
            or not isinstance(self.turn_indicator, (int, np.integer))
            or self.turn_indicator not in list(TurnIndicator)
        ):
            raise ValueError("plan turn_indicator must be a public TurnIndicator value")
        interval_ns = as_int64(self.interval_ns, "plan interval_ns")
        if interval_ns <= 0:
            raise ValueError("plan interval_ns must be positive")
        poses = _known_finite(self.poses, "plan poses")
        if poses.ndim != 3 or poses.shape[2] != 3 or 0 in poses.shape:
            raise ValueError("plan poses must have shape [K,N,3] with K >= 1 and N >= 1")
        if timestamp_ns + poses.shape[1] * interval_ns > _INT64_MAX:
            raise ValueError("plan pose times must fit in int64")
        if self.scores is not None:
            scores = _known_finite(self.scores, "plan scores")
            if scores.shape != poses.shape[:1]:
                raise ValueError("plan scores must have one value per candidate")

    def timestamps_ns(self) -> np.ndarray:
        """Recording-clock times of poses, starting one interval after the plan reference time."""
        self.validate()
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
class PlanningOutputs:
    """Module outputs for one input Scene."""

    meta: OutputMetadata
    outputs: Sequence[PlanningOutput] = field(default_factory=list)

    def validate(self):
        validate_output_keys(self.outputs, PlanningOutput)
        self.meta.validate()
        for row in self.outputs:
            row.validate()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import planning_output_pb2

        if validate:
            validate_output_keys(self.outputs, PlanningOutput)
            self.meta.validate()
        return planning_output_pb2.PlanningOutputs(
            meta=self.meta.to_proto(),
            outputs=[row.to_proto(validate=validate) for row in self.outputs],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True, expected_scene_sha256=None):
        if not message.HasField("meta"):
            raise ValueError("output meta is required")
        meta = OutputMetadata.from_proto(message.meta)
        check_scene_digest(meta, expected_scene_sha256)
        if validate:
            meta.validate()
        batch = cls(
            meta,
            [PlanningOutput.from_proto(row, validate=validate) for row in message.outputs],
        )
        if validate:
            validate_output_keys(batch.outputs, PlanningOutput)
        return batch
