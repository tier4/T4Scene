"""Scene labels with optional recording-clock instants or time intervals."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np

from .tags import normalize_tags
from .timestamps import as_int64

if TYPE_CHECKING:
    from t4scene.protobuf import tags_pb2

    from .scene import T4Scene

#: ``window``: intervals that meet any time of the Scene; ``anchor``: those holding its
#: decision anchor, ``timestamps_ns[current_index]``.
Scope = Literal["window", "anchor"]


def _label(value, name):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty string without surrounding spaces")
    return value


@dataclass(frozen=True, slots=True)
class TagInterval:
    """Half-open recording-clock interval with an optional representative instant."""

    start_ns: int
    end_ns: int
    key_ns: int | None = None

    def validate(self) -> None:
        start = as_int64(self.start_ns, "tag interval start_ns")
        end = as_int64(self.end_ns, "tag interval end_ns")
        if end <= start:
            raise ValueError("tag interval end_ns must be greater than start_ns")
        if (
            self.key_ns is not None
            and not start <= as_int64(self.key_ns, "tag interval key_ns") < end
        ):
            raise ValueError("tag interval key_ns must fall within the interval")


@dataclass(frozen=True, slots=True)
class Tag:
    key: str
    value: str

    def validate(self):
        if ":" in _label(self.key, "tag key"):
            raise ValueError("a tag key must not contain ':'")
        _label(self.value, "tag value")


@dataclass(frozen=True, slots=True)
class TagGroup:
    values: tuple[Tag, ...]
    at_ns: int | None = None
    interval: TagInterval | None = None

    def validate(self):
        if not self.values:
            raise ValueError("tag group requires key/value pairs")
        for value in self.values:
            value.validate()
        if len(set(self.values)) != len(self.values):
            raise ValueError("duplicate tag in group")
        if self.at_ns is not None:
            as_int64(self.at_ns, "tag at_ns")
            if self.interval is not None:
                raise ValueError("tag at_ns and interval are mutually exclusive")
        if self.interval is not None:
            self.interval.validate()

    def meets(self, first_ns: int, last_ns: int) -> bool:
        if self.at_ns is not None:
            return first_ns <= self.at_ns <= last_ns
        if self.interval is not None:
            return self.interval.start_ns <= last_ns and self.interval.end_ns > first_ns
        return True


def validate_tags(tags):
    for group in tags:
        group.validate()


def legacy_tags(strings):
    return [TagGroup((Tag(*label.split(":", 1)),)) for label in normalize_tags(strings)]


def scene_tags(tags, scene: T4Scene, *, scope: Scope = "window") -> tuple[str, ...]:
    """Distinct key:value strings applying anywhere in the window or at its anchor."""
    times = np.asarray(scene.timestamps_ns)
    if scope == "window":
        first, last = int(times[0]), int(times[-1])
    elif scope == "anchor":
        first = last = int(times[scene.current_index])
    else:
        raise ValueError("scope must be 'window' or 'anchor'")
    return normalize_tags(
        [
            f"{tag.key}:{tag.value}"
            for group in tags
            if group.meets(first, last)
            for tag in group.values
        ]
    )


@dataclass(slots=True)
class TagTaxonomy:
    version: str
    description: str | None = None

    def validate(self):
        _label(self.version, "tag taxonomy version")
        if self.description is not None:
            _label(self.description, "tag taxonomy description")


@dataclass(slots=True)
class T4SceneTags:
    """A collection for exchanging tags independently of Scene metadata."""

    scene_id: str
    tags: list[TagGroup] = field(default_factory=list)

    tag_taxonomy: TagTaxonomy | None = None

    def validate(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("tag scene_id must be a nonempty string")
        if self.tag_taxonomy is not None:
            self.tag_taxonomy.validate()
        validate_tags(self.tags)

    def scene_tags(self, scene: T4Scene, *, scope: Scope = "window") -> tuple[str, ...]:
        if self.scene_id != scene.scene_metadata.scene_id:
            raise ValueError("tags must match the Scene ID")
        return scene_tags(self.tags, scene, scope=scope)

    def to_proto(self, *, validate: bool = True) -> tags_pb2.T4SceneTags:
        from t4scene.protobuf.tag_sets import tag_set_to_proto

        return tag_set_to_proto(self, validate=validate)

    @classmethod
    def from_proto(cls, message: tags_pb2.T4SceneTags, *, validate: bool = True) -> T4SceneTags:
        from t4scene.protobuf.tag_sets import tag_set_from_proto

        return tag_set_from_proto(message, validate=validate)

    @classmethod
    def from_legacy_scene(cls, scene):
        """Extract the released string tags before re-encoding a v0.1 Scene."""
        from google.protobuf.unknown_fields import UnknownFieldSet

        labels = [
            f.data.decode("utf-8")
            for f in UnknownFieldSet(scene.scene_metadata)
            if f.field_number == 3 and f.wire_type == 2
        ]
        return cls(scene.scene_metadata.scene_id, legacy_tags(labels))
