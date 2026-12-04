"""Public object categories and packed object observations."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import IntEnum
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .array_ops import array_mask

if TYPE_CHECKING:
    import torch
else:
    from .array_ops import torch

from .array_ops import (
    Array,
    concatenate_optional,
    is_tensor,
    optional_row,
    slice_rows,
    stack_optional,
    to_numpy,
    validate_shape,
    validate_snapshot,
)
from .array_ops import validate_offsets
from .timestamps import validate_timestamp


class ObjectCategory(IntEnum):
    """Source-independent object semantics."""

    UNKNOWN = 0  # The source explicitly reports an unknown object category.
    VEHICLE = 1  # A motor vehicle whose more specific class is not known.
    CAR = 2
    TRUCK = 3
    BUS = 4
    MOTORCYCLE = 5
    BICYCLE = 6  # May include its rider, depending on the source.
    PEDESTRIAN = 7
    TRAILER = 8
    ANIMAL = 9
    HAZARD = 10  # Source-classified driving hazard.
    OVER_DRIVABLE = 11  # Safe to drive over, e.g. a leaf.
    UNDER_DRIVABLE = 12  # Safe to drive under, e.g. an overpass.


#: Per-object string columns: rows are strings or None, not arrays.
_STRING_COLUMNS = ("track_ids", "class_names")
#: AnnotationSequence.source: who made the annotations.
ANNOTATION_SOURCES = ("human", "online", "auto_label")


@dataclass(slots=True)
class ObjectAttributes:
    """One row per observed object; None fields are absent.

    Numeric components may be masked independently, including z/height and vx/vy.
    Orientations instead mask the entire quaternion. Unmasked zeros are valid values.
    """

    positions: Array  # [N,3]: x/y/z, m in owning Frame/Scene coordinates.
    headings: Array | None = None  # [N]: yaw in owning Frame/Scene axes, rad.
    velocities: Array | None = (
        None  # [N,2]: vx/vy, m/s in Frame/Scene axes; mask each missing component.
    )
    accelerations: Array | None = None  # [N,2]: ax/ay, m/s^2 in Frame/Scene axes.
    labels: Array | None = None  # [N]: public ObjectCategory indices
    track_ids: Sequence[str | None] | None = (
        None  # [N] stable source IDs; None per row if identity is unavailable.
    )
    orientations: Array | None = None  # [N,4]: object -> Frame quaternion, x/y/z/w
    # [N] in [0,1], masked where unknown: the producer's probability that labels[i] is the
    # object's class, and that the object exists. None: the producer stated none.
    label_probabilities: Array | None = field(default=None, kw_only=True)
    existence_probabilities: Array | None = field(default=None, kw_only=True)
    # [N]: the source's own class name for each object, verbatim; None per row if unknown.
    class_names: Sequence[str | None] | None = field(default=None, kw_only=True)

    @validate_snapshot
    def validate(self) -> None:
        if np.ndim(self.positions) != 2 or np.shape(self.positions)[1] != 3:
            raise ValueError("positions must have shape [N,3]")
        count = len(self.positions)
        for name, tail in (
            ("headings", ()),
            ("velocities", (2,)),
            ("accelerations", (2,)),
            ("labels", ()),
            ("orientations", (4,)),
            ("label_probabilities", ()),
            ("existence_probabilities", ()),
        ):
            validate_shape(getattr(self, name), (count, *tail), name)
        for name in ("label_probabilities", "existence_probabilities"):
            value = getattr(self, name)
            if value is None:
                continue
            values = np.ma.asarray(value)
            if values.dtype.kind != "f":
                raise ValueError(f"{name} must be floating point")
            known = values.compressed()
            if not (np.isfinite(known).all() and (known >= 0).all() and (known <= 1).all()):
                raise ValueError(f"{name} must lie in [0, 1] where known")
        if self.orientations is not None:
            values = np.ma.asarray(self.orientations)
            mask = array_mask(values)
            if np.any(mask.any(axis=1) != mask.all(axis=1)):
                raise ValueError("orientations must mask an entire unavailable quaternion")
            known = np.asarray(values)[~mask.any(axis=1)]
            if not np.isfinite(known).all() or not np.allclose(
                np.linalg.norm(known, axis=1), 1.0, atol=1e-6
            ):
                raise ValueError("orientations must contain normalized finite quaternions")
        if self.track_ids is not None and len(self.track_ids) != count:
            raise ValueError("track_ids must align with positions")
        if self.class_names is not None:
            if len(self.class_names) != count:
                raise ValueError("class_names must align with positions")
            if any(not (v is None or (isinstance(v, str) and v)) for v in self.class_names):
                raise ValueError("class_names must be nonempty strings or None")
        if self.labels is not None:
            labels = np.ma.asarray(self.labels)
            if labels.dtype.kind not in "iu":
                raise ValueError("labels must contain public integer category indices")
            if not np.isin(labels.compressed(), list(ObjectCategory)).all():
                raise ValueError("labels contain an unknown public category index")

    def __len__(self):
        return len(self.positions)

    def take(self, indices):
        """Select object rows, retaining a row axis even for a single object."""
        selection = indices if isinstance(indices, slice) else np.atleast_1d(indices)
        if not isinstance(selection, slice) and not len(selection):
            selection = np.empty(0, dtype=np.int64)
        indices = (
            range(*selection.indices(len(self)))
            if isinstance(selection, slice)
            else np.atleast_1d(np.arange(len(self))[selection])
        )
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name in ("vertices", "offsets"):
                continue
            if value is None:
                values[field.name] = None
            elif field.name in _STRING_COLUMNS and not isinstance(selection, slice):
                values[field.name] = tuple(value[int(i)] for i in indices)
            else:
                values[field.name] = (
                    slice_rows(value, selection)
                    if isinstance(selection, slice)
                    else value[selection]
                )
        if isinstance(self, PolygonAnnotations) and self.vertices is not None:
            if isinstance(selection, slice) and selection.step in (None, 1):
                start, stop, _ = selection.indices(len(self))
                stop = max(start, stop)
                lo, hi = self.offsets[start], self.offsets[stop]
                values["vertices"] = slice_rows(self.vertices, slice(lo, hi))
                values["offsets"] = self.offsets[start : stop + 1] - lo
            else:
                rings = [self.vertices[self.offsets[i] : self.offsets[i + 1]] for i in indices]
                values["vertices"] = (
                    (torch.cat(rings) if rings else self.vertices[:0])
                    if is_tensor(self.vertices)
                    else (np.concatenate(rings) if rings else np.empty((0, 2)))
                )
                values["offsets"] = np.cumsum([0, *map(len, rings)], dtype=np.int64)
        return type(self)(**values)

    @classmethod
    def concatenate(cls, groups):
        """Pack same-kind groups, masking optional columns absent in some groups."""
        groups = [group for group in groups if group is not None]
        values = {}
        for field in fields(cls):
            name = field.name
            if name in ("vertices", "offsets", "footprint_available"):
                continue
            known = [getattr(group, name) for group in groups if getattr(group, name) is not None]
            if not known:
                values[name] = np.empty((0, 3)) if name == "positions" else None
            elif name in _STRING_COLUMNS:
                values[name] = tuple(
                    item
                    for group in groups
                    for item in (
                        (None,) * len(group)
                        if getattr(group, name) is None
                        else getattr(group, name)
                    )
                )
            else:
                values[name] = concatenate_optional(
                    [getattr(group, name) for group in groups], [len(group) for group in groups]
                )
        if issubclass(cls, PolygonAnnotations) and any(g.vertices is not None for g in groups):
            counts, vertices, available = [], [], []
            for group in groups:
                counts.extend(
                    np.zeros(len(group), dtype=np.int64)
                    if group.offsets is None
                    else np.diff(to_numpy(group.offsets, copy_arrays=False))
                )
                available.extend(
                    np.zeros(len(group), bool)
                    if group.footprint_available is None
                    else to_numpy(group.footprint_available, copy_arrays=False)
                )
                if group.vertices is not None:
                    vertices.append(group.vertices)
            values.update(
                vertices=concatenate_optional(vertices, [len(v) for v in vertices]),
                offsets=np.cumsum([0, *counts], dtype=np.int64),
                footprint_available=np.asarray(available, dtype=bool),
            )
        return cls(**values)


@dataclass(slots=True)
class BoxAnnotations(ObjectAttributes):
    """Boxes: dimensions are width/length/height in object axes, metres."""

    dimensions: Array | None = None  # [N,3]

    @validate_snapshot
    def validate(self):
        ObjectAttributes.validate(self)
        validate_shape(self.dimensions, (len(self), 3), "box dimensions")


@dataclass(slots=True)
class CylinderAnnotations(ObjectAttributes):
    """Cylinders: dimensions are reported width/length/height in object axes, metres."""

    dimensions: Array | None = None  # [N,3]

    @validate_snapshot
    def validate(self):
        ObjectAttributes.validate(self)
        validate_shape(self.dimensions, (len(self), 3), "cylinder dimensions")


@dataclass(slots=True)
class PolygonAnnotations(ObjectAttributes):
    """BEV footprints in Frame/Scene XY, with optional object-axis heights.

    Each known footprint is a simple counterclockwise ring without holes or a
    repeated closing vertex. No full 3D polyhedron is implied. Missing geometry
    does not remove the object's identity or other measured attributes.
    """

    vertices: Array | None = None  # [V,2], metres; fully known vertices.
    offsets: Array | None = None  # [N+1], boundaries into vertices.
    footprint_available: Array | None = None  # [N], fully known bools.
    heights: Array | None = None  # [N], metres.

    @validate_snapshot
    def validate(self):
        ObjectAttributes.validate(self)
        validate_shape(self.heights, (len(self),), "polygon heights")
        geometry = (self.vertices, self.offsets, self.footprint_available)
        if all(value is None for value in geometry):
            return
        if any(value is None for value in geometry):
            raise ValueError("polygon vertices, offsets and availability must be supplied together")
        validate_shape(self.vertices, (len(self.vertices), 2), "polygon vertices")
        validate_shape(self.offsets, (len(self) + 1,), "polygon offsets")
        validate_offsets(self.offsets, len(self.vertices))
        _validate_available(self.footprint_available, len(self), "polygon footprint")
        if array_mask(self.vertices).any() or not np.isfinite(self.vertices).all():
            raise ValueError("polygon vertices must be fully known and finite")
        from shapely.geometry import Polygon

        for i, available in enumerate(self.footprint_available):
            ring = self.vertices[self.offsets[i] : self.offsets[i + 1]]
            if not available:
                if len(ring):
                    raise ValueError("unavailable polygon must have no vertices")
                continue
            if len(ring) < 3 or len(np.unique(ring, axis=0)) != len(ring):
                raise ValueError(
                    "polygon needs at least three distinct vertices without a closing duplicate"
                )
            polygon = Polygon(ring)
            if not polygon.is_valid or polygon.area <= 0 or not polygon.exterior.is_ccw:
                raise ValueError(
                    "polygon must be a simple counterclockwise ring with positive area"
                )


_GROUP_TYPES = {
    "boxes": BoxAnnotations,
    "cylinders": CylinderAnnotations,
    "polygons": PolygonAnnotations,
}


@dataclass(slots=True)
class Annotations:
    """One batch grouped by geometry; identity is shared across groups, row numbers are not.

    None/empty groups contain no objects of that kind in this observed batch.
    A missing batch is represented by None at the Frame/sequence boundary.
    """

    boxes: BoxAnnotations | None = None
    cylinders: CylinderAnnotations | None = None
    polygons: PolygonAnnotations | None = None
    timestamp_ns: int | None = None

    def __len__(self):
        return sum(len(group) for _, group in self.iter_groups())

    def iter_groups(self):
        """Yield (kind, group) in box/cylinder/polygon order."""
        for name in _GROUP_TYPES:
            group = getattr(self, name)
            if group is not None:
                yield name, group

    def iter_objects(self):
        """Yield (kind, group, row), without copying arrays or inventing global slots."""
        for name, group in self.iter_groups():
            for i in range(len(group)):
                yield name, group, i

    def get_by_id(self, track_id):
        """Return (kind, group, row), or None; absent IDs cannot be looked up."""
        if track_id is None:
            raise ValueError("lookup requires a known track ID")
        for name, group, i in self.iter_objects():
            if group.track_ids is not None and group.track_ids[i] == track_id:
                return name, group, i
        return None

    @validate_snapshot
    def validate(self, *, unique_ids=True):
        validate_timestamp(self.timestamp_ns, (), "annotation timestamp_ns")
        ids = []
        for name, group in self.iter_groups():
            if type(group) is not _GROUP_TYPES[name]:
                raise ValueError(f"{name} requires {_GROUP_TYPES[name].__name__}")
            group.validate()
            if group.track_ids is not None:
                if any(
                    value is not None and not isinstance(value, str) for value in group.track_ids
                ):
                    raise ValueError("track IDs must be strings or None")
                ids.extend(value for value in group.track_ids if value is not None)
        if unique_ids and len(ids) != len(set(ids)):
            raise ValueError("known track IDs must be unique across all geometry groups in a batch")


def _validate_available(value, count, name):
    validate_shape(value, (count,), name + " availability")
    if value is None or np.asarray(value).dtype.kind != "b" or array_mask(value).any():
        raise ValueError(name + " availability must be fully known booleans")


@dataclass(slots=True)
class AnnotationSequence:
    """Packed geometry groups, each with independent time-to-object offsets."""

    values: Annotations
    available: Array  # [T], False=missing batch; True may contain zero objects.
    box_offsets: Array | None = None  # [T+1], required exactly when boxes exists.
    cylinder_offsets: Array | None = None
    polygon_offsets: Array | None = None
    timestamps_ns: Array | None = None  # [T], batch times; mask unknown.
    # Who made the annotations (ANNOTATION_SOURCES): "human"; "online", the vehicle's own
    # perception output recorded while driving (causal); "auto_label", an offline
    # auto-labeling model's output. None: not stated.
    source: str | None = field(default=None, kw_only=True)

    def at(self, index):
        index = range(len(self.available))[index]
        if not self.available[index]:
            return None
        groups = {}
        for name, group in self.values.iter_groups():
            offsets = getattr(self, _offset_name(name))
            groups[name] = group.take(slice(int(offsets[index]), int(offsets[index + 1])))
        return Annotations(**groups, timestamp_ns=optional_row(self.timestamps_ns, index))

    @classmethod
    def from_frames(cls, frames, *, validate=True):
        """Pack batches, validating each unless the caller already validated them.

        ``validate=False`` is for unchanged views of a validated sequence and
        separately validated replacements. It does not mark the result valid;
        explicit sequence/Scene validation still checks every packed column.
        """
        values, offsets = {}, {}
        if validate:
            for frame in frames:
                if frame is not None:
                    frame.validate()
        for name, group_type in _GROUP_TYPES.items():
            groups = [None if frame is None else getattr(frame, name) for frame in frames]
            if any(group is not None for group in groups):
                values[name] = group_type.concatenate(groups)
                offsets[_offset_name(name)] = np.cumsum(
                    [0, *[0 if group is None else len(group) for group in groups]], dtype=np.int64
                )
        return cls(
            Annotations(**values),
            np.array([frame is not None for frame in frames], bool),
            **offsets,
            timestamps_ns=stack_optional(
                [None if frame is None else frame.timestamp_ns for frame in frames]
            ),
        )

    @validate_snapshot
    def validate(self, count):
        if self.source is not None and self.source not in ANNOTATION_SOURCES:
            raise ValueError(f"annotation source must be one of {', '.join(ANNOTATION_SOURCES)}")
        validate_timestamp(self.timestamps_ns, (count,), "annotation timestamps_ns")
        if self.values.timestamp_ns is not None:
            raise ValueError("packed objects use sequence timestamps, not one batch timestamp")
        _validate_available(self.available, count, "annotation")
        self.values.validate(unique_ids=False)
        for name in _GROUP_TYPES:
            group = getattr(self.values, name)
            offsets = getattr(self, _offset_name(name))
            if group is None:
                if offsets is not None:
                    raise ValueError("offsets require the corresponding annotation group")
                continue
            if offsets is None:
                raise ValueError("each annotation group requires time offsets")
            validate_shape(offsets, (count + 1,), name + " offsets")
            validate_offsets(offsets, len(group))
            if np.any((~self.available) & (np.diff(offsets) != 0)):
                raise ValueError("unavailable annotations cannot contain object rows")
        for i in np.flatnonzero(self.available):
            # IDs may repeat across time, but never within one batch.
            ids = []
            for name, group in self.values.iter_groups():
                if group.track_ids is not None:
                    offsets = getattr(self, _offset_name(name))
                    ids.extend(
                        x for x in group.track_ids[offsets[i] : offsets[i + 1]] if x is not None
                    )
            if len(ids) != len(set(ids)):
                raise ValueError(
                    "known track IDs must be unique across all geometry groups in a batch"
                )


def _offset_name(group):
    return {
        "boxes": "box_offsets",
        "cylinders": "cylinder_offsets",
        "polygons": "polygon_offsets",
    }[group]
