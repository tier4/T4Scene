"""Convert the experimental public Scene without silently dropping fields."""

from collections.abc import Callable
from copy import copy
from dataclasses import fields
from operator import index

import numpy as np
from google.protobuf.unknown_fields import UnknownFieldSet

from t4scene.data.tag_set import TagTaxonomy, legacy_tags
from .tag_sets import read_tags, write_tags
from t4scene.data.output import SceneOutput, SceneOutputs
from t4scene.data.ego import EgoSequence
from t4scene.data.objects import ObjectSequence, LabelTaxonomy
from t4scene.data.scene import ModelData, SceneMetadata, T4Scene

from ._generated import t4_scene_pb2 as pb
from .blocks import (
    read_block,
    read_blocks,
    read_fields,
    read_sensors,
    write_block,
    write_blocks,
)
from .maps import MapResourceStore
from .model_data import model_data_from_proto, model_data_to_proto


def to_proto(
    scene: T4Scene, *, map_resources: MapResourceStore | None = None, validate: bool = True
) -> pb.T4Scene:
    """Encode public fields and portable model_data without running model logic.

    ``validate=False`` skips Scene semantics for already validated inputs.
    Wire shape/dtype checks still apply.

    Model data keys stay opaque. Unsupported value types are rejected even
    when Scene semantic validation is disabled.
    """
    from t4scene.data.array_ops import contains_tensor, to_numpy

    model_data = scene.model_data
    if model_data is not None:
        scene = copy(scene)
        scene.model_data = None
    if contains_tensor(scene):
        scene = to_numpy(scene, detach=True, copy_arrays=False)
    excluded = (
        "scene_metadata",
        "current_index",
        "ego",
        "object_annotations",
        "outputs",
        "map",
        "routes",
        "traffic_lights",
        "cameras",
        "lidar",
        "model_data",
    )
    if validate:
        scene.validate()
    result = pb.T4Scene(current_index=scene.current_index)
    metadata = result.scene_metadata
    metadata.scene_id = scene.scene_metadata.scene_id
    metadata.attributes.update(scene.scene_metadata.attributes)
    if scene.scene_metadata.object_annotation_source is not None:
        metadata.object_annotation_source = pb.SceneMetadata.ObjectAnnotationSource.Value(
            scene.scene_metadata.object_annotation_source.upper()
        )
    taxonomy = scene.scene_metadata.label_taxonomy
    if taxonomy is not None:
        metadata.label_taxonomy.version = taxonomy.version
        metadata.label_taxonomy.mapping.update(taxonomy.mapping)
    if scene.scene_metadata.tag_taxonomy is not None:
        write_block(scene.scene_metadata.tag_taxonomy, metadata.tag_taxonomy)
    write_tags(scene.scene_metadata.tags, metadata.tags)
    if scene.outputs is not None:
        result.outputs.CopyFrom(scene.outputs.to_proto(validate=False))
    if scene.scene_metadata.recording_id is not None:
        metadata.recording_id = scene.scene_metadata.recording_id
    if scene.scene_metadata.vehicle_id is not None:
        metadata.vehicle_id = scene.scene_metadata.vehicle_id
    write_block(scene, result, exclude=excluded)
    if scene.ego is not None:
        write_block(scene.ego, result.ego)
    if scene.object_annotations is not None:
        write_block(scene.object_annotations, result.object_annotations)
    write_blocks(scene, result, map_resources)
    if model_data is not None:
        result.model_data.CopyFrom(model_data_to_proto(model_data))
    return result


def _window_edges(offsets, start, stop, rows, size, name):
    """Return the packed boundaries of rows ``[start, stop)`` as indices.

    ``slice_time`` uses them to index a column, where a negative or decreasing
    stored value would silently select other rows. Only the boundaries of the
    window are checked; one at either end of the column must be that end, or
    the window would silently drop packed values.
    """
    if offsets is None:
        raise ValueError(f"{name} are required")
    edges = np.asarray(offsets)
    if edges.ndim != 1 or len(edges) != rows + 1 or edges.dtype.kind not in "iu":
        raise ValueError(f"{name} must hold one integer boundary per row and a final one")
    part = edges[start : stop + 1]
    if np.ma.getmaskarray(offsets[start : stop + 1]).any() or (
        part[0] < 0 or part[-1] > size or np.any(part[1:] < part[:-1])
    ):
        raise ValueError(f"{name} must be increasing boundaries inside their column")
    if (start == 0 and part[0] != 0) or (stop == rows and part[-1] != size):
        raise ValueError(f"{name} must start at zero and end at their column's length")
    return int(part[0]), int(part[-1])


def _window_rows(rows):
    """Return the window bounds as Python integers, so NumPy scalars cannot overflow."""
    start, stop = rows
    if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
        raise TypeError("window rows must be integers")
    return index(start), index(stop)


def _check_window_offsets(scene, start, stop):
    """Check every packed offset that cutting rows ``[start, stop)`` will index with."""
    count = len(scene.timestamps_ns)
    if not 0 <= start < stop <= count:
        raise ValueError("window rows must be in bounds")
    annotations = scene.object_annotations
    if annotations is not None:
        for kind, group in annotations.values.iter_groups():
            name = {"boxes": "box", "cylinders": "cylinder", "polygons": "polygon"}[kind]
            lo, hi = _window_edges(
                getattr(annotations, name + "_offsets"),
                start,
                stop,
                count,
                len(group),
                f"annotation {name} offsets",
            )
            if kind == "polygons" and group.vertices is not None:
                _window_edges(
                    group.offsets, lo, hi, len(group), len(group.vertices), "polygon vertex offsets"
                )
    signals = scene.traffic_lights
    if signals is not None:
        values = signals.values
        groups = 0 if values.group_ids is None else len(values.group_ids)
        lo, hi = _window_edges(
            signals.group_offsets, start, stop, count, groups, "traffic light group offsets"
        )
        if values.group_ids is not None:
            elements = [
                len(getattr(values, field.name))
                for field in fields(values)
                if field.name.startswith("element_")
                and field.name != "element_offsets"
                and getattr(values, field.name) is not None
            ]
            _window_edges(
                values.element_offsets,
                lo,
                hi,
                groups,
                min(elements, default=0),
                "traffic light element offsets",
            )


def _read_metadata_tags(metadata):
    # Released v0.1.0 used field 3 for repeated UTF-8 strings.
    legacy = tuple(
        field.data.decode("utf-8")
        for field in UnknownFieldSet(metadata)
        if field.field_number == 3 and field.wire_type == 2
    )
    if metadata.tags:
        if legacy:
            raise ValueError("mixed legacy and structured tags")
        return read_tags(metadata.tags)
    return legacy_tags(legacy)


def from_proto(
    message: pb.T4Scene,
    *,
    map_resources: MapResourceStore | None = None,
    validate: bool = True,
    rows: tuple[int, int] | None = None,
    current_index: int | None = None,
    slice_model_data: Callable[[ModelData, int, int], ModelData | None] | None = None,
) -> T4Scene:
    """Decode and validate the public Scene.

    ``validate=False`` skips Scene semantics. Wire structure checks remain enabled.

    ``rows=(start, stop)`` decodes only that window. The result equals
    ``from_proto(message).slice_time(start, stop)``, but camera, LiDAR and string
    rows outside the window are never decoded, and only the window is validated.
    The packed offsets that select the window are always checked, so a malformed
    stored offset cannot return another row's observations.
    ``current_index`` then replaces the message's current row, as an index into
    the stored rows, before the window is cut; the window must contain it. A
    message with nonempty ``model_data`` needs ``slice_model_data(payload, start,
    stop)``, which receives the decoded payload and the window's bounds in the
    stored rows, as in ``slice_time``; its result becomes the window's payload
    and None discards it.

    Unknown protobuf fields are not retained by the NumPy representation; this
    converter is not a forward-compatible relay for newer schema versions.
    """
    for name in ("scene_metadata", "timestamps_ns"):
        if not message.HasField(name):
            raise ValueError(f"missing required Scene field: {name}")
    if rows is None and (current_index is not None or slice_model_data is not None):
        raise ValueError("current_index and slice_model_data require rows")
    window = rows is not None
    metadata = message.scene_metadata
    columns = read_fields(
        message,
        exclude=(
            "scene_metadata",
            "current_index",
            "ego",
            "object_annotations",
            "outputs",
            "map",
            "routes",
            "traffic_lights",
            "cameras",
            "lidar",
            "model_data",
        ),
    )
    annotations = None
    if message.HasField("object_annotations"):
        block = message.object_annotations
        for name in ("values", "available"):
            if not block.HasField(name):
                raise ValueError(f"missing required annotations field: {name}")
        annotations = read_block(block, ObjectSequence, lazy_strings=window)
    scene = T4Scene(
        scene_metadata=SceneMetadata(
            scene_id=metadata.scene_id,
            recording_id=metadata.recording_id if metadata.HasField("recording_id") else None,
            tags=_read_metadata_tags(metadata),
            attributes=dict(metadata.attributes),
            object_annotation_source=pb.SceneMetadata.ObjectAnnotationSource.Name(
                metadata.object_annotation_source
            ).lower()
            if metadata.object_annotation_source
            else None,
            label_taxonomy=LabelTaxonomy(
                metadata.label_taxonomy.version,
                dict(metadata.label_taxonomy.mapping),
            )
            if metadata.HasField("label_taxonomy")
            else None,
            tag_taxonomy=TagTaxonomy(
                metadata.tag_taxonomy.version,
                metadata.tag_taxonomy.description
                if metadata.tag_taxonomy.HasField("description")
                else None,
            )
            if metadata.HasField("tag_taxonomy")
            else None,
            vehicle_id=metadata.vehicle_id if metadata.HasField("vehicle_id") else None,
        ),
        current_index=message.current_index if current_index is None else current_index,
        model_data=model_data_from_proto(message.model_data)
        if message.HasField("model_data")
        else None,
        ego=read_block(message.ego, EgoSequence) if message.HasField("ego") else None,
        object_annotations=annotations,
        **read_blocks(
            message, map_resources, timestamps_ns=columns["timestamps_ns"], sensors=not window
        ),
        **columns,
    )
    if window:
        start, stop = _window_rows(rows)
        _check_window_offsets(scene, start, stop)
        scene = scene.slice_time(start, stop, slice_model_data=slice_model_data)
        for name, values in read_sensors(message, start, stop).items():
            setattr(scene, name, values)
    if message.HasField("outputs"):
        if window:
            stamps = set(map(int, scene.timestamps_ns))
            snapshots = message.outputs.outputs
            if validate:
                grid = set(map(int, columns["timestamps_ns"]))
                seen = set()
                for row in snapshots:
                    if (
                        not row.HasField("timestamp_ns")
                        or row.scene_id != metadata.scene_id
                        or row.timestamp_ns not in grid
                    ):
                        raise ValueError("output must match the Scene ID and a frame timestamp")
                    if row.timestamp_ns in seen:
                        raise ValueError("one output per Scene anchor is allowed")
                    seen.add(row.timestamp_ns)
            scene.outputs = SceneOutputs(
                [
                    SceneOutput.from_proto(row, validate=False)
                    for row in snapshots
                    if row.timestamp_ns in stamps
                ]
            )
        else:
            scene.outputs = SceneOutputs.from_proto(message.outputs, validate=False)
    if validate:
        scene.validate()
    return scene
