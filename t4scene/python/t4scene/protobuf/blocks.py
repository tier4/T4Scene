"""Map references, signals and already-loaded sensor payloads; no external IO."""

from dataclasses import fields

import numpy as np

from t4scene.data.camera import Camera, Cameras
from t4scene.data.ego import EgoShape
from t4scene.data.lidar import Lidar
from t4scene.data.objects import (
    Annotations,
    BoxAnnotations,
    CylinderAnnotations,
    PolygonAnnotations,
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

_BLOCK_TYPES = {
    cls.__name__: cls
    for cls in (
        EgoShape,
        Annotations,
        TrafficLights,
        BoxAnnotations,
        CylinderAnnotations,
        PolygonAnnotations,
    )
}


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


def write_block(source, target, *, exclude=()):
    """Encode explicit schema fields, preserving optional collection rows."""
    target.SetInParent()
    for field in fields(source):
        if field.name in exclude:
            continue
        value = getattr(source, field.name)
        if value is None:
            continue
        descriptor = target.DESCRIPTOR.fields_by_name.get(field.name)
        if descriptor is None:
            raise ValueError(f"unsupported field: {target.DESCRIPTOR.name}.{field.name}")
        if field.name == "timestamp_ns":
            value = optional_timestamp(value, f"{target.DESCRIPTOR.name} timestamp_ns")
            if value is None:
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


def read_fields(message, *, exclude=()):
    values = {}
    for field, value in message.ListFields():
        if field.name in exclude:
            continue
        if field.message_type is None:
            values[field.name] = value
            continue
        kind = field.message_type.name
        if kind in NUMERIC_KINDS:
            decoded = read_numeric(message, field, value)
        elif kind == "StringColumn":
            decoded = _read_strings(value)
        elif kind in _BLOCK_TYPES:
            if kind in (
                "BoxAnnotations",
                "CylinderAnnotations",
                "PolygonAnnotations",
            ) and not value.HasField("positions"):
                raise ValueError("annotations require positions")
            decoded = read_block(value, _BLOCK_TYPES[kind])
        else:
            raise ValueError(f"unsupported block: {kind}")
        values[field.name] = decoded
    return values


def read_block(message, cls):
    return cls(**read_fields(message))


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


def read_blocks(message, map_resources, *, timestamps_ns):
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
    if message.HasField("cameras"):
        registers = []
        for row in message.cameras.rows:
            if not row.HasField("value"):
                registers.append(None)
                continue
            register = {}
            for value in row.value.cameras:
                # A required constructor argument can still have proto3's default
                # value; ListFields() omits an empty name.
                camera = Camera(name=value.name, **read_fields(value, exclude=("name",)))
                if camera.name in register:
                    raise ValueError("duplicate camera name")
                register[camera.name] = camera
            registers.append(Cameras(register))
        result["cameras"] = registers
    if message.HasField("lidar"):
        result["lidar"] = [
            read_block(row.value, Lidar) if row.HasField("value") else None
            for row in message.lidar.rows
        ]
    return result
