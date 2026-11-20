"""Ordered route segments referencing the owning Frame's Lanelet2 map."""

from dataclasses import dataclass
from operator import index as integer_index
from typing import Sequence

import numpy as np

from .array_ops import Array, array_mask, contains_tensor, is_tensor, to_numpy, validate_snapshot
from .timestamps import optional_timestamp, validate_timestamp


@dataclass(slots=True)
class RouteSegment:
    """Alternative lanes for one route section; geometry belongs to the map."""

    lane_ids: Sequence[int]
    preferred_lane_id: int | None = None

    def validate(self) -> None:
        values = list(self.lane_ids)
        if not values:
            raise ValueError("route segment requires at least one lane")
        if self.preferred_lane_id is not None:
            values.append(self.preferred_lane_id)
        if any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in values
        ):
            raise ValueError("route lane IDs must be known integers")
        if self.preferred_lane_id is not None and self.preferred_lane_id not in self.lane_ids:
            raise ValueError("preferred lane must belong to its route segment")


@dataclass(slots=True)
class RouteData:
    """Route observation with its original message time, when supplied."""

    segments: Sequence[RouteSegment]
    timestamp_ns: int | None = None

    @property
    def lane_ids(self) -> tuple[int, ...]:
        """Derived flattened membership, preserving order and repetitions."""
        return tuple(lane for segment in self.segments for lane in segment.lane_ids)

    @property
    def preferred_lane_ids(self) -> tuple[int, ...]:
        """Derived preferred path; segments without a preference are omitted."""
        return tuple(s.preferred_lane_id for s in self.segments if s.preferred_lane_id is not None)

    def validate(self) -> None:
        validate_timestamp(self.timestamp_ns, (), "route timestamp_ns")
        for segment in self.segments:
            if not isinstance(segment, RouteSegment):
                raise ValueError("route requires RouteSegment objects, not flattened lane IDs")
            segment.validate()


@dataclass(slots=True)
class RouteSequence:
    """Shared route observations selected by one index per Scene frame."""

    rows: Sequence[RouteData]
    indices: Array  # int64[T]; -1 selects no observation.

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> RouteData | None:
        index = integer_index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        selected = int(self.indices[index])
        if not -1 <= selected < len(self.rows):
            raise ValueError("route index must be -1 or refer to a stored route")
        return None if selected == -1 else self.rows[selected]

    @classmethod
    def from_samples(cls, samples):
        """Pack repeated observations, or return None if all are missing."""
        rows, indices, known = [], [], {}
        previous = object()
        selected = -1
        for route in samples:
            if route is not previous:
                previous = route
                selected = -1
                if route is not None:
                    snapshot = (
                        to_numpy(route, detach=True, copy_arrays=False)
                        if contains_tensor(route)
                        else route
                    )
                    snapshot.validate()
                    key = (
                        optional_timestamp(snapshot.timestamp_ns, "route timestamp_ns"),
                        tuple(
                            (tuple(segment.lane_ids), segment.preferred_lane_id)
                            for segment in snapshot.segments
                        ),
                    )
                    if key not in known:
                        known[key] = len(rows)
                        rows.append(route)
                    selected = known[key]
            indices.append(selected)
        return cls(rows, np.asarray(indices, dtype=np.int64)) if rows else None

    def slice_time(self, start: int, stop: int):
        start, stop = integer_index(start), integer_index(stop)
        if not 0 <= start < stop <= len(self):
            raise ValueError("route time slice must be nonempty and in bounds")
        selected = self.indices[start:stop]
        if is_tensor(selected):
            used, inverse = selected.unique(sorted=True, return_inverse=True)
        else:
            used, inverse = np.unique(selected, return_inverse=True)
        missing = int(used[0]) == -1
        return RouteSequence(
            [self.rows[int(i)] for i in used if int(i) >= 0],
            inverse - int(missing),
        )

    @validate_snapshot
    def validate_indices(self, count=None) -> None:
        indices = np.asarray(self.indices)
        if indices.dtype != np.dtype("int64") or indices.ndim != 1:
            raise ValueError("route indices must be a one-dimensional int64 array")
        if array_mask(self.indices).any():
            raise ValueError("route indices must be fully known")
        if count is not None and len(indices) != count:
            raise ValueError("route indices must match the Scene frame count")
        if np.any(indices < -1) or np.any(indices >= len(self.rows)):
            raise ValueError("route index must be -1 or refer to a stored route")

    @validate_snapshot
    def validate(self, count=None) -> None:
        self.validate_indices(count)
        for row in self.rows:
            row.validate()
