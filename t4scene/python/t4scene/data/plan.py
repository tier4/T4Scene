"""A planner's output: candidate ego trajectories from a Scene's decision anchor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .array_ops import Array, array_mask, validate_snapshot
from .ego import TurnIndicator
from .timestamps import as_int64

if TYPE_CHECKING:
    from t4scene.protobuf import ego_plan_pb2

    from .scene import T4Scene

_INT64_MAX = (1 << 63) - 1
_HEX = frozenset("0123456789abcdef")

#: The Scene fields a planner may state it read, by T4Scene field name.
PLAN_INPUTS = (
    "ego",
    "annotations",
    "map",
    "routes",
    "traffic_lights",
    "cameras",
    "lidar",
    "goal_poses_3d",
    "start_poses_3d",
    "model_data",
)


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

    ``scene_id`` identifies a sample within its source, so the key is unique only
    within one source. ``is_for`` compares the key and nothing else; a caller that
    holds Scenes of several sources scopes the lookup itself, for example by
    ``scene_sha256``.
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
    # SHA-256 (64 lowercase hex) of the stored Scene the plan was made from, as read.
    scene_sha256: str | None = None

    @classmethod
    def for_scene(
        cls,
        scene: T4Scene,
        poses: Array,
        interval_ns: int,
        scores: Array | None = None,
        *,
        turn_indicator: TurnIndicator | None = None,
        scene_sha256: str | None = None,
    ) -> EgoPlan:
        """Key a planner's poses to ``scene`` and its decision anchor.

        ``scene_sha256`` is the digest of the stored Scene ``scene`` was read from, when
        the caller has it; a Scene does not carry its own digest.
        """
        anchor = int(scene.timestamps_ns[scene.current_index])
        return cls(
            scene.scene_metadata.scene_id,
            anchor,
            interval_ns,
            poses,
            scores,
            turn_indicator,
            scene_sha256,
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
        # int64 wraparound is exact: a valid plan ends within int64.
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
        if self.scene_sha256 is not None and (
            not isinstance(self.scene_sha256, str)
            or len(self.scene_sha256) != 64
            or not _HEX.issuperset(self.scene_sha256)
        ):
            raise ValueError("plan scene_sha256 must be 64 lowercase hex characters")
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

    def to_proto(self, *, validate: bool = True) -> ego_plan_pb2.EgoPlan:
        """Create a Protobuf snapshot; tensors are copied to CPU without gradients."""
        from t4scene.protobuf.plans import plan_to_proto

        return plan_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: ego_plan_pb2.EgoPlan, *, validate: bool = True) -> EgoPlan:
        """Decode a Protobuf message into a NumPy-backed plan with read-only arrays."""
        from t4scene.protobuf.plans import plan_from_proto

        return plan_from_proto(message, validate=validate)


@dataclass(slots=True)
class PlanSource:
    """What made a set of plans. Every field states one thing; none is free-form text."""

    name: str  # Method name, the same across its revisions.
    revision: str | None = None  # The model or code revision that made the plans.
    training_data: str | None = None  # What it was trained on, e.g. a data list and version.
    # The Scene fields the planner read (from PLAN_INPUTS), each once; empty: not stated.
    inputs: Sequence[str] = ()
    parameters: int | None = None  # The model's number of parameters.

    def validate(self) -> None:
        for name in ("name", "revision", "training_data"):
            value = getattr(self, name)
            if (value is not None or name == "name") and (not isinstance(value, str) or not value):
                raise ValueError(f"plan source {name} must be a nonempty string")
        inputs = list(self.inputs)
        if any(value not in PLAN_INPUTS for value in inputs):
            raise ValueError(f"plan source inputs must be among {', '.join(PLAN_INPUTS)}")
        if len(set(inputs)) != len(inputs):
            raise ValueError("plan source inputs must not repeat")
        if self.parameters is not None and (
            isinstance(self.parameters, (bool, np.bool_))
            or not isinstance(self.parameters, (int, np.integer))
            or not 0 <= self.parameters < 1 << 64
        ):
            raise ValueError("plan source parameters must be a nonnegative uint64")


@dataclass(slots=True)
class EgoPlans:
    """The plans of one planner over one source of Scenes, each for a different anchor.

    ``(scene_id, timestamp_ns)`` is unique only within a source, so a collection
    refuses two plans with the same key. Keep one collection per source.
    """

    plans: Sequence[EgoPlan] = field(default_factory=list)
    source: PlanSource | None = None  # What made the plans.

    def __len__(self) -> int:
        return len(self.plans)

    def find(self, scene: T4Scene) -> EgoPlan | None:
        """The plan made from ``scene`` at its decision anchor, if there is one.

        A linear scan. For many lookups, index the plans once by
        ``(plan.scene_id, plan.timestamp_ns)``.
        """
        return next((plan for plan in self.plans if plan.is_for(scene)), None)

    def validate(self) -> None:
        if self.source is not None:
            if not isinstance(self.source, PlanSource):
                raise ValueError("plans source must be a PlanSource")
            self.source.validate()
        keys = set()
        for plan in self.plans:
            if not isinstance(plan, EgoPlan):
                raise ValueError("plans requires EgoPlan objects")
            plan.validate()
            key = (plan.scene_id, int(plan.timestamp_ns))
            if key in keys:
                raise ValueError("plans must have one plan per Scene anchor")
            keys.add(key)

    def to_proto(self, *, validate: bool = True) -> ego_plan_pb2.EgoPlans:
        """Create a Protobuf snapshot of every plan."""
        from t4scene.protobuf.plans import plans_to_proto

        return plans_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: ego_plan_pb2.EgoPlans, *, validate: bool = True) -> EgoPlans:
        """Decode a Protobuf message into NumPy-backed plans."""
        from t4scene.protobuf.plans import plans_from_proto

        return plans_from_proto(message, validate=validate)
