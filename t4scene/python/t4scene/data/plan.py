"""A planner's output: candidate ego trajectories from a trajectory reference time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .array_ops import Array, array_mask, validate_snapshot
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

    interval_ns: int
    poses: Array
    scores: Array | None = None
    turn_indicator: TurnIndicator | None = None
    timestamp_ns: int | None = None

    def reference_time(self, anchor_ns: int) -> int:
        return as_int64(
            anchor_ns if self.timestamp_ns is None else self.timestamp_ns, "plan timestamp_ns"
        )

    @validate_snapshot
    def validate(self, timestamp_ns: int) -> None:
        timestamp_ns = self.reference_time(timestamp_ns)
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

    def timestamps_ns(self, anchor_ns: int) -> np.ndarray:
        """Recording-clock times of poses, starting one interval after the plan reference time."""
        self.validate(anchor_ns)
        steps = np.arange(1, self.poses.shape[1] + 1, dtype=np.int64)
        return np.int64(self.reference_time(anchor_ns)) + steps * np.int64(self.interval_ns)
