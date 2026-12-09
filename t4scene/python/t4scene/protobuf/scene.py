"""Convert the experimental public Scene without silently dropping fields."""

from collections.abc import Callable
from copy import copy
from dataclasses import fields
from operator import index

import numpy as np
from t4scene.data.array_ops import _map_arrays
from t4scene.data.tags import normalize_tags

from t4scene.data.ego import EgoSequence
from t4scene.data.objects import ObjectSequence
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
        "annotations",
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
    metadata.tags.extend(normalize_tags(scene.scene_metadata.tags))
    if scene.scene_metadata.object_annotation_source is not None:
        metadata.object_annotation_source = pb.SceneMetadata.ObjectAnnotationSource.Value(
            scene.scene_metadata.object_annotation_source.upper()
        )
    if scene.scene_metadata.recording_id is not None:
        metadata.recording_id = scene.scene_metadata.recording_id
    if scene.scene_metadata.vehicle_id is not None:
        metadata.vehicle_id = scene.scene_metadata.vehicle_id
    write_block(scene, result, exclude=excluded)
    if scene.ego is not None:
        write_block(scene.ego, result.ego)
    if scene.annotations is not None:
        write_block(scene.annotations, result.annotations)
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
    annotations = scene.annotations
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


def _compact_window_storage(scene, columns):
    """Keep selected columns from pinning the bytes of the full stored Scene."""

    def trim(array):
        base = array
        while isinstance(base, np.ndarray):
            base = base.base
        if isinstance(base, bytes) and len(base) > array.nbytes:
            return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)
        return array

    def compact(array, _field_name):
        if np.ma.isMaskedArray(array):
            data, mask = array.data, array.mask
            trimmed_data, trimmed_mask = trim(data), trim(mask)
            if trimmed_data is not data or trimmed_mask is not mask:
                return np.ma.MaskedArray(trimmed_data, mask=trimmed_mask, copy=False)
            return array
        return trim(array)

    for name in (*columns, "ego", "annotations", "traffic_lights"):
        setattr(scene, name, _map_arrays(getattr(scene, name), compact))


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

    ``rows=(start, stop)`` returns the selected window. The result equals
    ``from_proto(message).slice_time(start, stop)``. Camera, LiDAR and string
    rows are decoded only for the window. Numeric columns are read before
    slicing. Slices of SDK time columns retain only their selected bytes.
    The packed offsets that select the window are always checked, so a malformed
    stored offset cannot return another row's observations.
    ``current_index`` then replaces the message's current row, as an index into
    the stored rows, before the window is cut; the window must contain it. A
    message with nonempty ``model_data`` needs ``slice_model_data(payload, start,
    stop)``, which receives the decoded payload and the window's bounds in the
    stored rows, as in ``slice_time``; its result becomes the window's payload
    and None discards it. Return a copy of a model array slice when its
    original backing buffer should be released.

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
            "annotations",
            "map",
            "routes",
            "traffic_lights",
            "cameras",
            "lidar",
            "model_data",
        ),
    )
    annotations = None
    if message.HasField("annotations"):
        block = message.annotations
        for name in ("values", "available"):
            if not block.HasField(name):
                raise ValueError(f"missing required annotations field: {name}")
        annotations = read_block(block, ObjectSequence, lazy_strings=window)
    scene = T4Scene(
        scene_metadata=SceneMetadata(
            scene_id=metadata.scene_id,
            tags=tuple(metadata.tags),
            recording_id=metadata.recording_id if metadata.HasField("recording_id") else None,
            object_annotation_source=pb.SceneMetadata.ObjectAnnotationSource.Name(
                metadata.object_annotation_source
            ).lower()
            if metadata.object_annotation_source
            else None,
            vehicle_id=metadata.vehicle_id if metadata.HasField("vehicle_id") else None,
        ),
        current_index=message.current_index if current_index is None else current_index,
        model_data=model_data_from_proto(message.model_data)
        if message.HasField("model_data")
        else None,
        ego=read_block(message.ego, EgoSequence) if message.HasField("ego") else None,
        annotations=annotations,
        **read_blocks(
            message, map_resources, timestamps_ns=columns["timestamps_ns"], sensors=not window
        ),
        **columns,
    )
    if window:
        start, stop = _window_rows(rows)
        _check_window_offsets(scene, start, stop)
        scene = scene.slice_time(start, stop, slice_model_data=slice_model_data)
        _compact_window_storage(scene, columns)
        for name, values in read_sensors(message, start, stop).items():
            setattr(scene, name, values)
    if validate:
        scene.validate()
    return scene
