"""Map references, signals and already-loaded sensor payloads; no external IO."""

from dataclasses import fields

import numpy as np

from t4scene.data.perception import Detections
from t4scene.data.camera import Camera, Cameras
from t4scene.data.ego import EgoShape
from t4scene.data.lidar import Lidar
from t4scene.data.objects import (
    Objects,
    BoxObjects,
    CylinderObjects,
    PolygonObjects,
)
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence
from t4scene.data.timestamps import optional_timestamp

from .arrays import (
    NUMERIC_KINDS,
    read_numeric,
    write_numeric,
)
from t4scene.data.map import MapData

from .maps import map_from_proto, map_to_proto
from .routes import read_routes, write_routes

_BLOCK_TYPES: dict[str, type] = {
    cls.__name__: cls
    for cls in (
        EgoShape,
        Objects,
        TrafficLights,
        BoxObjects,
        CylinderObjects,
        PolygonObjects,
    )
}


_BLOCK_TYPES.update(
    {name: Detections for name in ("BoxDetections", "CylinderDetections", "PolygonDetections")}
)


def _write_strings(values, target):
    target.SetInParent()
    mask = np.ma.getmaskarray(values) if np.ma.isMaskedArray(values) else [False] * len(values)
    for value, missing in zip(values, mask, strict=True):
        row = target.values.add()
        if value is not None and not missing:
            if not isinstance(value, str):
                raise ValueError("string columns require strings or missing values")
            row.value = value


def _read_strings(message):
    return [row.value if row.HasField("value") else None for row in message.values]


class _StringRows:
    """A StringColumn whose rows are decoded when read.

    A slice returns a list, as slicing the decoded column does, so cutting a
    window out of a long column decodes only the rows of the window.
    """

    __slots__ = ("_rows",)

    def __init__(self, message):
        self._rows = message.values

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _read_strings_rows(self._rows[index])
        row = self._rows[index]
        return row.value if row.HasField("value") else None

    def __iter__(self):
        return iter(_read_strings_rows(self._rows))


def _read_strings_rows(rows):
    return [row.value if row.HasField("value") else None for row in rows]


def write_block(source, target, *, exclude=()):
    """Encode explicit schema fields, preserving optional collection rows."""
    target.SetInParent()
    for field in fields(source):
        if field.name in exclude:
            continue
        value = getattr(source, field.name)
        if value is None:
            if isinstance(source, Detections) and field.name == "objects":
                raise ValueError("detection group requires objects")
            continue
        descriptor = target.DESCRIPTOR.fields_by_name.get(field.name)
        if descriptor is None:
            raise ValueError(f"unsupported field: {target.DESCRIPTOR.name}.{field.name}")
        if field.name == "timestamp_ns":
            value = optional_timestamp(value, f"{target.DESCRIPTOR.name} timestamp_ns")
            if value is None:
                continue
        if descriptor.enum_type is not None:
            # An enum travels as its value name in lower case, e.g. "online" for ONLINE.
            entry = descriptor.enum_type.values_by_name.get(str(value).upper())
            if entry is None or entry.number == 0:
                raise ValueError(f"unsupported {target.DESCRIPTOR.name}.{field.name}: {value!r}")
            setattr(target, field.name, entry.number)
            continue
        if field.name == "source_label_names":
            target.source_label_names.update(value)
            continue
        if descriptor.is_repeated:
            getattr(target, field.name).extend(value)
            continue
        if descriptor.message_type is None:
            setattr(target, field.name, value)
            continue
        kind = descriptor.message_type.name
        if kind in NUMERIC_KINDS:
            write_numeric(target, field.name, value)
            continue
        dest = getattr(target, field.name)
        if kind == "StringColumn":
            _write_strings(value, dest)
        elif kind in _BLOCK_TYPES:
            write_block(value, dest)
        else:
            raise ValueError(f"unsupported block: {kind}")


def read_fields(message, *, exclude=(), lazy_strings=False):
    """Decode the set fields of ``message``.

    ``lazy_strings`` leaves string columns undecoded until their rows are read.
    """
    values = {}
    for field, value in message.ListFields():
        if field.name in exclude:
            continue
        if field.enum_type is not None:
            entry = field.enum_type.values_by_number.get(value)
            if entry is None:
                raise ValueError(f"unknown {message.DESCRIPTOR.name}.{field.name} value {value}")
            values[field.name] = entry.name.lower()
            continue
        if field.name == "source_label_names":
            values[field.name] = dict(value)
            continue
        if field.message_type is None:
            values[field.name] = tuple(value) if field.is_repeated else value
            continue
        kind = field.message_type.name
        if kind in NUMERIC_KINDS:
            decoded = read_numeric(message, field, value)
        elif kind == "StringColumn":
            decoded = _StringRows(value) if lazy_strings else _read_strings(value)
        elif kind in _BLOCK_TYPES:
            if kind in (
                "BoxObjects",
                "CylinderObjects",
                "PolygonObjects",
            ) and not value.HasField("positions"):
                raise ValueError("annotations require positions")
            if _BLOCK_TYPES[kind] is Detections and not value.HasField("objects"):
                raise ValueError("detection group requires objects")
            decoded = read_block(value, _BLOCK_TYPES[kind], lazy_strings=lazy_strings)
        else:
            raise ValueError(f"unsupported block: {kind}")
        values[field.name] = decoded
    return values


def read_block(message, cls, *, lazy_strings=False):
    return cls(**read_fields(message, lazy_strings=lazy_strings))


def write_blocks(scene, message, map_resources):
    if scene.map is not None:
        if isinstance(scene.map, MapData):
            if map_resources is None:
                raise ValueError("encoding a loaded map requires map_resources and export_map()")
            message.map.CopyFrom(map_resources.reference(scene.map))
        else:
            message.map.CopyFrom(map_to_proto(scene.map))
    if scene.routes is not None:
        write_routes(scene.routes, len(scene.timestamps_ns), message.routes)
    if scene.traffic_lights is not None:
        write_block(scene.traffic_lights, message.traffic_lights)
    if scene.cameras is not None:
        message.cameras.SetInParent()
        for register in scene.cameras:
            row = message.cameras.rows.add()
            if register is not None:
                row.value.SetInParent()
                for name, camera in register.cameras.items():
                    if name != camera.name:
                        raise ValueError("camera register key must match camera name")
                    if camera.image is not None and camera.image.dtype != np.uint8:
                        raise ValueError("camera image must be uint8 [H,W,3] RGB")
                    write_block(camera, row.value.cameras.add())
    if scene.lidar is not None:
        message.lidar.SetInParent()
        for lidar in scene.lidar:
            row = message.lidar.rows.add()
            if lidar is not None:
                write_block(lidar, row.value)


def read_blocks(message, map_resources, *, timestamps_ns, sensors=True):
    """Decode the map, routes and signals, and the sensor rows unless ``sensors`` is false."""
    result = {}
    if message.HasField("map"):
        result["map"] = (
            map_resources.resolve(message.map)
            if map_resources is not None
            else map_from_proto(message.map)
        )
    if message.HasField("routes"):
        result["routes"] = read_routes(message.routes, len(timestamps_ns))
    if message.HasField("traffic_lights"):
        for name in ("values", "group_offsets", "available"):
            if not message.traffic_lights.HasField(name):
                raise ValueError(f"traffic light sequence requires {name}")
        result["traffic_lights"] = read_block(message.traffic_lights, TrafficLightSequence)
    if sensors:
        result.update(read_sensors(message))
    return result


_CALIBRATION = ("camera2ego_rotation", "camera2ego_translation", "intrinsics", "distortion")


def _read_camera(value, calibrations):
    """Decode one camera, sharing the arrays of a calibration seen before.

    A camera without an image differs between rows only in its time, and its
    decoded arrays are read-only, so one decoded calibration serves every row.
    """
    present = tuple(field.name for field, _ in value.ListFields())
    if "image" in present or "annotations" in present:
        # A required constructor argument can still have proto3's default
        # value; ListFields() omits an empty name.
        return Camera(name=value.name, **read_fields(value, exclude=("name",)))
    key = (
        value.name,
        present,
        *(getattr(value, name).SerializeToString(deterministic=True) for name in _CALIBRATION),
    )
    shared = calibrations.get(key)
    if shared is None:
        shared = calibrations[key] = read_fields(value, exclude=("name", "timestamp_ns"))
    return Camera(
        name=value.name,
        timestamp_ns=value.timestamp_ns if "timestamp_ns" in present else None,
        **shared,
    )


def read_sensors(message, start=0, stop=None):
    """Decode the camera and LiDAR rows in ``[start, stop)``; no other row is touched."""
    result = {}
    if message.HasField("cameras"):
        calibrations = {}
        registers = []
        for row in message.cameras.rows[start:stop]:
            if not row.HasField("value"):
                registers.append(None)
                continue
            register = {}
            for value in row.value.cameras:
                camera = _read_camera(value, calibrations)
                if camera.name in register:
                    raise ValueError("duplicate camera name")
                register[camera.name] = camera
            registers.append(Cameras(register))
        result["cameras"] = registers
    if message.HasField("lidar"):
        result["lidar"] = [
            read_block(row.value, Lidar) if row.HasField("value") else None
            for row in message.lidar.rows[start:stop]
        ]
    return result
