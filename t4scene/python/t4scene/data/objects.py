"""Public object categories and packed object observations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ._perception_labels_v1 import PerceptionLabelV1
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
    validate_source_ids,
    validate_snapshot,
)
from .array_ops import validate_offsets
from .timestamps import as_int64, validate_timestamp


def validate_source_label_names(names):
    if not isinstance(names, Mapping):
        raise ValueError("source_label_names must map uint32 IDs to names")
    for key, name in names.items():
        if not 0 <= as_int64(key, "source_label_names key") <= np.iinfo(np.uint32).max:
            raise ValueError("source_label_names keys must fit in uint32")
        if not isinstance(name, str) or not name:
            raise ValueError("source_label_names requires nonempty names")


# Compatibility name for consumers of the original numeric vocabulary.
ObjectCategory = PerceptionLabelV1
_PUBLIC_LABEL_IDS = tuple(label.value for label in PerceptionLabelV1)


@dataclass(slots=True)
class ObjectAttributes:
    """One row per observed object; None fields are absent.

    Numeric components may be masked independently, including z/height and vx/vy.
    Orientations mask the entire quaternion. A public label of zero means UNKNOWN.
    Known source labels span the full uint32 range, including zero.
    """

    positions: Array  # [N,3]: x/y/z, m in owning Frame/Scene coordinates.
    headings: Array | None = None  # [N]: yaw in owning Frame/Scene axes, rad.
    velocities: Array | None = (
        None  # [N,2]: vx/vy, m/s in Frame/Scene axes; mask each missing component.
    )
    accelerations: Array | None = None  # [N,2]: ax/ay, m/s^2 in Frame/Scene axes.
    labels: Array | None = None  # [N]: integer IDs in the shared public label catalog
    source_label: Array | None = field(default=None, kw_only=True)
    track_ids: Sequence[str | None] | None = (
        None  # [N] stable source IDs; None per row if identity is unavailable.
    )
    orientations: Array | None = None  # [N,4]: object -> Frame quaternion, x/y/z/w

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
            ("source_label", ()),
            ("orientations", (4,)),
        ):
            validate_shape(getattr(self, name), (count, *tail), name)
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
        if self.source_label is not None:
            validate_source_ids(self.source_label)
        if self.track_ids is not None and len(self.track_ids) != count:
            raise ValueError("track_ids must align with positions")
        if self.labels is not None:
            labels = np.ma.asarray(self.labels)
            if labels.dtype.kind not in "iu":
                raise ValueError("labels must contain public integer category indices")
            if not np.isin(labels.compressed(), _PUBLIC_LABEL_IDS).all():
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
            elif field.name == "track_ids" and not isinstance(selection, slice):
                values[field.name] = tuple(value[int(i)] for i in indices)
            elif isinstance(selection, slice):
                values[field.name] = slice_rows(value, selection)
            elif is_tensor(value) and value.dtype == getattr(torch, "uint32", None):
                # Older Torch kernels can gather int32 rows with the same bit layout.
                values[field.name] = value.view(torch.int32)[selection].view(value.dtype)
            else:
                values[field.name] = value[selection]
        if isinstance(self, PolygonObjects) and self.vertices is not None:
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
            elif name == "track_ids":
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
                columns = [getattr(group, name) for group in groups]
                if name == "source_label":
                    # A common integer dtype keeps mixed columns out of floating-point arithmetic.
                    numpy_dtype = np.int64 if any(is_tensor(ids) for ids in columns) else np.uint32
                    for i, ids in enumerate(columns):
                        if ids is not None:
                            validate_source_ids(ids)
                            columns[i] = (
                                ids.long()
                                if is_tensor(ids)
                                else np.asanyarray(ids).astype(numpy_dtype, copy=False)
                            )
                values[name] = concatenate_optional(columns, [len(group) for group in groups])
        if issubclass(cls, PolygonObjects) and any(g.vertices is not None for g in groups):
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
class BoxObjects(ObjectAttributes):
    """Boxes: dimensions are width/length/height in object axes, metres."""

    dimensions: Array | None = None  # [N,3]

    @validate_snapshot
    def validate(self):
        ObjectAttributes.validate(self)
        validate_shape(self.dimensions, (len(self), 3), "box dimensions")


@dataclass(slots=True)
class CylinderObjects(ObjectAttributes):
    """Cylinders: dimensions are reported width/length/height in object axes, metres."""

    dimensions: Array | None = None  # [N,3]

    @validate_snapshot
    def validate(self):
        ObjectAttributes.validate(self)
        validate_shape(self.dimensions, (len(self), 3), "cylinder dimensions")


@dataclass(slots=True)
class PolygonObjects(ObjectAttributes):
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
        offsets = validate_offsets(self.offsets, len(self.vertices))
        _validate_available(self.footprint_available, len(self), "polygon footprint")
        if array_mask(self.vertices).any() or not np.isfinite(self.vertices).all():
            raise ValueError("polygon vertices must be fully known and finite")
        if np.iscomplexobj(self.vertices):
            raise ValueError("polygon vertices must be real coordinates")
        _validate_footprints(
            np.ma.getdata(self.vertices),
            offsets,
            np.asarray(np.ma.getdata(self.footprint_available), dtype=bool),
        )


def _validate_footprints(vertices, offsets, available):
    """Every polygon's rule, checked for all polygons at once; the first polygon that breaks
    one raises, with the message of the first rule it breaks.

    An unavailable polygon has no vertices; an available one has at least three distinct
    vertices and is a simple counterclockwise ring with positive area.
    """
    import shapely

    counts = np.diff(offsets)
    ring = np.repeat(np.arange(len(counts)), counts)
    # A ring repeats a vertex when two of its rows are equal: adjacent once sorted.
    order = np.lexsort((vertices[:, 1], vertices[:, 0], ring))
    rows, owners = vertices[order], ring[order]
    repeated = (owners[1:] == owners[:-1]) & (rows[1:] == rows[:-1]).all(axis=1)
    repeats = np.zeros(len(counts), dtype=bool)
    repeats[owners[1:][repeated]] = True
    empty_missing = ~available & (counts != 0)
    too_few = available & ((counts < 3) | repeats)
    candidates = available & ~too_few
    malformed = np.zeros(len(counts), dtype=bool)
    if candidates.any():
        rings = shapely.linearrings(
            vertices[np.repeat(candidates, counts)],
            indices=np.repeat(np.arange(candidates.sum()), counts[candidates]),
        )
        polygons = shapely.polygons(rings)
        malformed[candidates] = (
            ~shapely.is_valid(polygons)
            | (shapely.area(polygons) <= 0)
            | ~shapely.is_ccw(shapely.get_exterior_ring(polygons))
        )
    broken = np.flatnonzero(empty_missing | too_few | malformed)
    if not len(broken):
        return
    first = broken[0]
    if empty_missing[first]:
        raise ValueError("unavailable polygon must have no vertices")
    if too_few[first]:
        raise ValueError(
            "polygon needs at least three distinct vertices without a closing duplicate"
        )
    raise ValueError("polygon must be a simple counterclockwise ring with positive area")


_GROUP_TYPES = {
    "boxes": BoxObjects,
    "cylinders": CylinderObjects,
    "polygons": PolygonObjects,
}


@dataclass(slots=True)
class Objects:
    """One batch grouped by geometry; identity is shared across groups, row numbers are not.

    None/empty groups contain no objects of that kind in this observed batch.
    A missing batch is represented by None at the Frame/sequence boundary.
    """

    boxes: BoxObjects | None = None
    cylinders: CylinderObjects | None = None
    polygons: PolygonObjects | None = None
    timestamp_ns: int | None = None
    source_label_names: dict[int, str] = field(default_factory=dict)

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
        validate_timestamp(self.timestamp_ns, (), "object batch timestamp_ns")
        validate_source_label_names(self.source_label_names)
        self._validate_groups(self.source_label_names, unique_ids=unique_ids)

    def _validate_groups(self, source_label_names, *, unique_ids=True):
        ids = []
        for name, group in self.iter_groups():
            if type(group) is not _GROUP_TYPES[name]:
                raise ValueError(f"{name} requires {_GROUP_TYPES[name].__name__}")
            group.validate()
            if group.source_label is not None and source_label_names is not None:
                column = group.source_label
                known = column.compressed() if np.ma.isMaskedArray(column) else column
                if any(int(key) not in source_label_names for key in np.unique(known)):
                    raise ValueError("source_label ID missing from source_label_names")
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
class ObjectSequence:
    """Packed geometry groups, each with independent time-to-object offsets."""

    values: Objects
    available: Array  # [T], False=missing batch; True may contain zero objects.
    box_offsets: Array | None = None  # [T+1], required exactly when boxes exists.
    cylinder_offsets: Array | None = None
    polygon_offsets: Array | None = None
    timestamps_ns: Array | None = None  # [T], batch times; mask unknown.
    source_label_names: dict[int, str] = field(default_factory=dict)

    def at(self, index):
        index = range(len(self.available))[index]
        if not self.available[index]:
            return None
        groups = {}
        for name, group in self.values.iter_groups():
            offsets = getattr(self, _offset_name(name))
            groups[name] = group.take(slice(int(offsets[index]), int(offsets[index + 1])))
        return Objects(
            **groups,
            timestamp_ns=optional_row(self.timestamps_ns, index),
            source_label_names=dict(self.source_label_names),
        )

    @classmethod
    def from_frames(cls, frames, *, validate=True):
        """Pack batches, validating each unless the caller already validated them.

        ``validate=False`` is for unchanged views of a validated sequence and
        separately validated replacements. It does not mark the result valid;
        explicit sequence/Scene validation still checks every packed column.
        """
        frames = tuple(frames)
        values, offsets = {}, {}
        names = {}
        for frame in frames:
            if frame is None:
                continue
            if validate:
                frame.validate()
            for key, label in frame.source_label_names.items():
                if names.setdefault(key, label) != label:
                    raise ValueError(f"conflicting source_label_names for ID {key}")
        for name, group_type in _GROUP_TYPES.items():
            groups = [None if frame is None else getattr(frame, name) for frame in frames]
            if any(group is not None for group in groups):
                values[name] = group_type.concatenate(groups)
                offsets[_offset_name(name)] = np.cumsum(
                    [0, *[0 if group is None else len(group) for group in groups]], dtype=np.int64
                )
        return cls(
            Objects(**values),
            np.array([frame is not None for frame in frames], bool),
            **offsets,
            source_label_names=names,
            timestamps_ns=stack_optional(
                [None if frame is None else frame.timestamp_ns for frame in frames]
            ),
        )

    @validate_snapshot
    def validate(self, count):
        validate_timestamp(self.timestamps_ns, (count,), "object sequence timestamps_ns")
        if self.values.timestamp_ns is not None:
            raise ValueError("packed objects use sequence timestamps, not one batch timestamp")
        _validate_available(self.available, count, "object sequence")
        if self.values.source_label_names:
            raise ValueError("packed source_label_names belong on the object sequence")
        replace(self.values, source_label_names=self.source_label_names).validate(unique_ids=False)
        for name in _GROUP_TYPES:
            group = getattr(self.values, name)
            offsets = getattr(self, _offset_name(name))
            if group is None:
                if offsets is not None:
                    raise ValueError("offsets require the corresponding object group")
                continue
            if offsets is None:
                raise ValueError("each object group requires time offsets")
            validate_shape(offsets, (count + 1,), name + " offsets")
            validate_offsets(offsets, len(group))
            if np.any((~self.available) & (np.diff(offsets) != 0)):
                raise ValueError("unavailable object batches cannot contain object rows")
        if not any(group.track_ids is not None for _, group in self.values.iter_groups()):
            return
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


# SDK names used by v0.1.0 callers.
Annotations = Objects
BoxAnnotations = BoxObjects
CylinderAnnotations = CylinderObjects
PolygonAnnotations = PolygonObjects

AnnotationSequence = ObjectSequence
