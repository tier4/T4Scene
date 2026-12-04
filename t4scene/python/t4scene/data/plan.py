"""A planner's output: candidate ego trajectories from a Scene's decision anchor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .array_ops import Array, array_mask, validate_snapshot
from .ego import TurnIndicator
from .timestamps import as_int64

if TYPE_CHECKING:
    from t4scene.protobuf import t4_scene_pb2

    from .scene import T4Scene

_INT64_MAX = (1 << 63) - 1


def _known_finite(value, name: str) -> np.ndarray:
    values = np.asarray(value)
    if values.dtype.kind != "f":
        raise ValueError(f"{name} must be floating point")
    if array_mask(value).any() or not np.isfinite(values).all():
        raise ValueError(f"{name} must be known and finite")
    return values


@dataclass(slots=True)
class EgoPlan:
    """Candidate trajectories a planner made from one Scene, in its anchor's vehicle axes.

    ``scene_id`` and ``timestamp_ns`` name the Scene the planner read and its
    decision anchor (``timestamps_ns[current_index]``). Pose ``n`` of every
    candidate is at ``timestamp_ns + (n + 1) * interval_ns``; the anchor pose is
    not stored. The poses do not change when the Scene is sliced or reanchored.
    """

    scene_id: str
    timestamp_ns: int
    interval_ns: int
    # float [K,N,3]: x, y in metres and yaw in radians, in the vehicle axes of
    # the ego pose at timestamp_ns. Candidate 0 is the plan the planner selects.
    poses: Array
    scores: Array | None = None  # float [K]; a higher score is preferred.
    # The planner's turn decision; None means it made none, which differs from DISABLED.
    turn_indicator: TurnIndicator | None = None
    # float [K,N,2]: planned velocity (m/s) and acceleration (m/s^2) at each pose,
    # as x and y components in the same vehicle axes as the poses.
    velocities: Array | None = None
    accelerations: Array | None = None

    @classmethod
    def for_scene(
        cls,
        scene: T4Scene,
        poses: Array,
        interval_ns: int,
        scores: Array | None = None,
        *,
        turn_indicator: TurnIndicator | None = None,
        velocities: Array | None = None,
        accelerations: Array | None = None,
    ) -> EgoPlan:
        """Key a planner's poses to ``scene`` and its decision anchor."""
        anchor = int(scene.timestamps_ns[scene.current_index])
        return cls(
            scene.scene_metadata.scene_id,
            anchor,
            interval_ns,
            poses,
            scores,
            turn_indicator,
            velocities,
            accelerations,
        )

    def is_for(self, scene: T4Scene) -> bool:
        """Whether this plan was made from ``scene`` at its decision anchor."""
        return self.scene_id == scene.scene_metadata.scene_id and int(self.timestamp_ns) == int(
            scene.timestamps_ns[scene.current_index]
        )

    @property
    def timestamps_ns(self) -> np.ndarray:
        """int64 [N]: the time of each pose on the Scene's clock."""
        steps = np.arange(1, self.poses.shape[1] + 1, dtype=np.int64)
        return np.int64(self.timestamp_ns) + steps * np.int64(self.interval_ns)

    @validate_snapshot
    def validate(self) -> None:
        if self.turn_indicator is not None and (
            isinstance(self.turn_indicator, (bool, np.bool_))
            or not isinstance(self.turn_indicator, (int, np.integer))
            or self.turn_indicator not in list(TurnIndicator)
        ):
            raise ValueError("plan turn_indicator must be a public TurnIndicator value")
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("plan scene_id must be a nonempty string")
        timestamp_ns = as_int64(self.timestamp_ns, "plan timestamp_ns")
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
        for name in ("velocities", "accelerations"):
            value = getattr(self, name)
            if value is not None and _known_finite(value, f"plan {name}").shape != (
                *poses.shape[:2],
                2,
            ):
                raise ValueError(f"plan {name} must have shape [K,N,2], one row per pose")

    def to_proto(self, *, validate: bool = True) -> t4_scene_pb2.EgoPlan:
        """Create a Protobuf snapshot; tensors are copied to CPU without gradients."""
        from t4scene.protobuf.plans import plan_to_proto

        return plan_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: t4_scene_pb2.EgoPlan, *, validate: bool = True) -> EgoPlan:
        """Decode a Protobuf message into a NumPy-backed plan with read-only arrays."""
        from t4scene.protobuf.plans import plan_from_proto

        return plan_from_proto(message, validate=validate)


@dataclass(slots=True)
class EgoPlans:
    """The plans of one planner, each for a different Scene anchor."""

    plans: Sequence[EgoPlan] = field(default_factory=list)
    producer: str | None = None  # Free-form planner identity, e.g. name and version.

    def __len__(self) -> int:
        return len(self.plans)

    def find(self, scene: T4Scene) -> EgoPlan | None:
        """The plan made from ``scene`` at its decision anchor, if there is one.

        A linear scan. For many lookups, index the plans once by
        ``(plan.scene_id, plan.timestamp_ns)``.
        """
        return next((plan for plan in self.plans if plan.is_for(scene)), None)

    def validate(self) -> None:
        if self.producer is not None and not isinstance(self.producer, str):
            raise ValueError("plans producer must be a string")
        keys = set()
        for plan in self.plans:
            if not isinstance(plan, EgoPlan):
                raise ValueError("plans requires EgoPlan objects")
            plan.validate()
            key = (plan.scene_id, int(plan.timestamp_ns))
            if key in keys:
                raise ValueError("plans must have one plan per Scene anchor")
            keys.add(key)

    def to_proto(self, *, validate: bool = True) -> t4_scene_pb2.EgoPlans:
        """Create a Protobuf snapshot of every plan."""
        from t4scene.protobuf.plans import plans_to_proto

        return plans_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: t4_scene_pb2.EgoPlans, *, validate: bool = True) -> EgoPlans:
        """Decode a Protobuf message into NumPy-backed plans."""
        from t4scene.protobuf.plans import plans_from_proto

        return plans_from_proto(message, validate=validate)
