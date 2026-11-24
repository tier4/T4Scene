"""Observed signal groups and elements, identified within one map."""

from dataclasses import dataclass
from enum import IntEnum
from operator import index as integer_index
from typing import Sequence

import numpy as np

from .array_ops import (
    Array,
    array_mask,
    concatenate_optional,
    optional_row,
    stack_optional,
    to_numpy,
    validate_snapshot,
)
from .array_ops import validate_offsets
from .timestamps import optional_timestamp, validate_timestamp


class SignalState(IntEnum):
    UNKNOWN = 0
    RED = 1
    YELLOW = 2
    GREEN = 3
    WHITE = 4
    NO_SIGNAL = 5


class SignalShape(IntEnum):
    UNKNOWN = 0
    CIRCLE = 1
    LEFT_ARROW = 2
    RIGHT_ARROW = 3
    UP_ARROW = 4
    UP_LEFT_ARROW = 5
    UP_RIGHT_ARROW = 6
    DOWN_ARROW = 7
    DOWN_LEFT_ARROW = 8
    DOWN_RIGHT_ARROW = 9
    CROSS = 10


class SignalStatus(IntEnum):
    UNKNOWN = 0
    OFF = 1
    ON = 2
    FLASHING = 3


@dataclass(slots=True)
class TrafficLights:
    """Raw signal observations at one time, before lane-specific interpretation.

    Group IDs identify map regulatory elements. Elements preserve their color,
    shape, status, confidence and available observation times. None/masks mean
    unavailable; UNKNOWN is an explicit observed value.
    """

    group_ids: Array | None = None  # [G] known int64 regulatory-element IDs.
    element_offsets: Array | None = (
        None  # [G+1] offsets into element columns; empty groups allowed.
    )
    element_colors: Array | None = None  # [E] SignalState UNKNOWN..WHITE; masks are missing.
    element_shapes: Array | None = None  # [E] SignalShape; None/mask when not observed.
    element_statuses: Array | None = None  # [E] SignalStatus.
    element_confidences: Array | None = None  # [E] confidence in [0,1]; mask unavailable values.
    element_timestamps_ns: Array | None = None  # [E] data reference times, integer ns.
    timestamp_ns: int | None = None  # Batch reference time, integer ns; None when unknown.

    @validate_snapshot
    def validate(self) -> None:
        validate_timestamp(self.timestamp_ns, (), "signal timestamp_ns")
        for name in ("group_ids",):
            value = getattr(self, name)
            if value is not None and (
                np.ndim(value) != 1
                or np.asarray(value).dtype.kind != "i"
                or array_mask(value).any()
            ):
                raise ValueError(f"{name} must be known signed integer IDs")
        if self.group_ids is not None:
            if self.element_offsets is None or self.element_colors is None:
                raise ValueError("signal groups require element offsets and colors")
            validate_offsets(self.element_offsets, len(self.element_colors))
            if len(self.element_offsets) != len(self.group_ids) + 1:
                raise ValueError("element offsets must delimit each signal group")
        elif self.element_offsets is not None or any(
            getattr(self, n) is not None for n in _ELEMENTS
        ):
            raise ValueError("signal elements require group IDs")
        for name in _ELEMENTS:
            value = getattr(self, name)
            if value is not None and (
                self.element_colors is None or np.shape(value) != (len(self.element_colors),)
            ):
                raise ValueError(f"{name} must align with its signal rows")
        for name, vocab in (
            ("element_colors", range(5)),
            ("element_shapes", SignalShape),
            ("element_statuses", SignalStatus),
        ):
            value = getattr(self, name)
            if value is not None:
                values = np.ma.asarray(value)
                if (
                    values.dtype.kind not in "iu"
                    or not np.isin(values.compressed(), list(vocab)).all()
                ):
                    raise ValueError(f"{name} must use the public integer vocabulary")
        if self.element_confidences is not None:
            confidences = np.ma.asarray(self.element_confidences).compressed()
            if not (
                np.isfinite(confidences).all() and ((confidences >= 0) & (confidences <= 1)).all()
            ):
                raise ValueError("signal confidences must lie in [0,1]")
        if self.element_timestamps_ns is not None:
            validate_timestamp(
                self.element_timestamps_ns,
                (len(self.element_timestamps_ns),),
                "element_timestamps_ns",
            )


_ELEMENTS = (
    "element_colors",
    "element_shapes",
    "element_statuses",
    "element_confidences",
    "element_timestamps_ns",
)


@dataclass(slots=True)
class TrafficLightSequence:
    """Packed signal columns; direct construction does not create per-time objects."""

    values: TrafficLights  # Concatenated original groups and elements.
    group_offsets: Array  # [T+1] boundaries into values.group_ids, or all zero if none.
    available: Array  # [T] bool: missing observation versus observed (possibly empty).
    timestamps_ns: Array | None = None  # [T] batch reference times, integer ns; mask unknown.

    def at(self, index: int) -> TrafficLights | None:
        index = integer_index(index)
        if not 0 <= index < len(self.available):
            raise IndexError(index)
        if not self.available[index]:
            return None
        result = TrafficLights(timestamp_ns=optional_row(self.timestamps_ns, index))
        g0, g1 = map(int, self.group_offsets[index : index + 2])
        if self.values.group_ids is not None:
            offsets = self.values.element_offsets
            if offsets is None:
                raise ValueError("signal groups require element offsets")
            e0, e1 = int(offsets[g0]), int(offsets[g1])
            result.group_ids = self.values.group_ids[g0:g1]
            result.element_offsets = offsets[g0 : g1 + 1] - e0
            for name in _ELEMENTS:
                value = getattr(self.values, name)
                setattr(result, name, None if value is None else value[e0:e1])
        return result

    @classmethod
    def from_frames(cls, frames: Sequence[TrafficLights | None]):
        groups = [0 if f is None or f.group_ids is None else len(f.group_ids) for f in frames]
        elements = [
            0 if f is None or f.element_colors is None else len(f.element_colors) for f in frames
        ]
        values = TrafficLights()
        for field in ("group_ids",):
            known = [
                getattr(f, field) for f in frames if f is not None and getattr(f, field) is not None
            ]
            if known:
                setattr(values, field, concatenate_optional(known, [len(v) for v in known]))
        if values.group_ids is not None:
            sizes = [
                np.diff(to_numpy(f.element_offsets, copy_arrays=False))
                for f in frames
                if f is not None and f.group_ids is not None
            ]
            values.element_offsets = np.r_[0, np.cumsum(np.concatenate(sizes), dtype=np.int64)]
        for name in _ELEMENTS:
            known = [
                getattr(f, name) for f in frames if f is not None and getattr(f, name) is not None
            ]
            if not known:
                continue
            rows = []
            for frame, count in zip(frames, elements, strict=True):
                value = None if frame is None else getattr(frame, name)
                if name == "element_timestamps_ns" and value is None and frame is not None:
                    inherited_timestamp = optional_timestamp(
                        frame.timestamp_ns, "signal timestamp_ns"
                    )
                    # Preserve an inherited batch reference when another frame
                    # introduces an explicit element-time column. Explicitly
                    # masked element times remain unavailable.
                    if inherited_timestamp is not None:
                        value = np.full(count, inherited_timestamp, dtype=np.int64)
                rows.append(value)
            setattr(values, name, concatenate_optional(rows, elements))
        available = np.array([f is not None for f in frames], dtype=bool)
        if available.any() and values.group_ids is None:
            values.group_ids = np.empty(0, dtype=np.int64)
            values.element_offsets = np.zeros(1, dtype=np.int64)
            values.element_colors = np.empty(0, dtype=np.uint8)
        return cls(
            values,
            np.cumsum([0, *groups], dtype=np.int64),
            available,
            stack_optional([None if f is None else f.timestamp_ns for f in frames]),
        )

    @validate_snapshot
    def validate(self, count: int) -> None:
        self.values.validate()
        if self.values.timestamp_ns is not None:
            raise ValueError("packed signals use per-time timestamps")
        validate_offsets(
            self.group_offsets, 0 if self.values.group_ids is None else len(self.values.group_ids)
        )
        if np.shape(self.group_offsets) != (count + 1,):
            raise ValueError("signal offsets must align with Scene times")
        if (
            np.shape(self.available) != (count,)
            or np.asarray(self.available).dtype.kind != "b"
            or array_mask(self.available).any()
        ):
            raise ValueError("signal availability must be known booleans [T]")
        if np.any(np.diff(self.group_offsets)[~self.available] != 0):
            raise ValueError("unavailable observations cannot contain signal rows")
        if np.any(self.available) and self.values.group_ids is None:
            raise ValueError("available signal observations require group columns")
        validate_timestamp(self.timestamps_ns, (count,), "signal timestamps_ns")
