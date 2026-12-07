"""Whole-sample and recording-clock interval labels on Scene metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Sequence

import numpy as np

from .tags import normalize_tags
from .timestamps import as_int64

if TYPE_CHECKING:
    from t4scene.protobuf import t4_scene_pb2

    from .scene import T4Scene

#: ``window``: intervals that meet any time of the Scene; ``anchor``: those holding its
#: decision anchor, ``timestamps_ns[current_index]``.
Scope = Literal["window", "anchor"]


def _label(value, name):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty string without surrounding spaces")
    return value


def _validate_pairs(tags):
    seen = set()
    for pair in tags:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("tags must be (key, value) pairs")
        key, value = pair
        if ":" in _label(key, "tag key"):
            raise ValueError("a tag key must not contain ':'")
        _label(value, "tag value")
        if (key, value) in seen:
            raise ValueError(f"tag {key}:{value} is listed twice in one interval")
        seen.add((key, value))


@dataclass(slots=True)
class TagInterval:
    """Labels of ``[start_ns, end_ns)`` on the recording clock; ``end_ns == start_ns`` is
    one instant. Optional ``key_ns`` marks a representative instant in that range."""

    start_ns: int
    end_ns: int
    tags: Sequence[tuple[str, str]]
    key_ns: int | None = None

    def validate(self) -> None:
        start = as_int64(self.start_ns, "tag interval start_ns")
        end = as_int64(self.end_ns, "tag interval end_ns")
        if end < start:
            raise ValueError("tag interval end_ns must not precede start_ns")
        if self.key_ns is not None and not self.contains(
            as_int64(self.key_ns, "tag interval key_ns")
        ):
            raise ValueError("tag interval key_ns must fall within the interval")
        if not self.tags:
            raise ValueError("a tag interval needs at least one tag")
        _validate_pairs(self.tags)

    def contains(self, time_ns: int) -> bool:
        if self.end_ns == self.start_ns:
            return time_ns == self.start_ns
        return self.start_ns <= time_ns < self.end_ns

    def meets(self, first_ns: int, last_ns: int) -> bool:
        """Whether the interval shares a time with ``[first_ns, last_ns]``."""
        if self.end_ns == self.start_ns:
            return first_ns <= self.start_ns <= last_ns
        return self.start_ns <= last_ns and self.end_ns > first_ns


@dataclass(slots=True)
class TagTaxonomy:
    version: str
    description: str | None = None

    def validate(self):
        _label(self.version, "tag taxonomy version")
        if self.description is not None:
            _label(self.description, "tag taxonomy description")


@dataclass(slots=True)
class TagSet:
    """Semantic labels for the whole sample and optional recording-clock intervals."""

    sample: Sequence[tuple[str, str]] = ()
    intervals: Sequence[TagInterval] = field(default_factory=list)

    @classmethod
    def from_legacy(cls, strings):
        return cls(tuple(tuple(label.split(":", 1)) for label in normalize_tags(strings)))

    def validate(self):
        _validate_pairs(self.sample)
        for interval in self.intervals:
            interval.validate()

    def scene_tags(self, scene: T4Scene, *, scope: Scope = "window") -> tuple[str, ...]:
        """``key:value`` tags of the intervals that meet the Scene (``window``) or hold its
        anchor (``anchor``), in first appearance order, each once."""
        times = np.asarray(scene.timestamps_ns)
        if scope == "window":
            first, last = int(times[0]), int(times[-1])
            selected = [i for i in self.intervals if i.meets(first, last)]
        elif scope == "anchor":
            anchor = int(times[scene.current_index])
            selected = [i for i in self.intervals if i.contains(anchor)]
        else:
            raise ValueError("scope must be 'window' or 'anchor'")
        return normalize_tags(
            [f"{k}:{v}" for k, v in self.sample] + [f"{k}:{v}" for i in selected for k, v in i.tags]
        )

    def to_proto(self, *, validate: bool = True) -> t4_scene_pb2.TagSet:
        from t4scene.protobuf.tag_sets import tag_set_to_proto

        return tag_set_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: t4_scene_pb2.TagSet, *, validate: bool = True) -> TagSet:
        from t4scene.protobuf.tag_sets import tag_set_from_proto

        return tag_set_from_proto(message, validate=validate)
