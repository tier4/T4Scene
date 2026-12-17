"""Numeric array wire representation."""

import math
from dataclasses import dataclass

import numpy as np

from ._generated import common_pb2 as pb
from .fixed import FIXED, cast_numeric

_DTYPES = {
    pb.NumericArray.BOOL: np.dtype("bool"),
    pb.NumericArray.INT8: np.dtype("i1"),
    pb.NumericArray.INT16: np.dtype("<i2"),
    pb.NumericArray.INT32: np.dtype("<i4"),
    pb.NumericArray.INT64: np.dtype("<i8"),
    pb.NumericArray.UINT8: np.dtype("u1"),
    pb.NumericArray.UINT16: np.dtype("<u2"),
    pb.NumericArray.UINT32: np.dtype("<u4"),
    pb.NumericArray.UINT64: np.dtype("<u8"),
    pb.NumericArray.FLOAT16: np.dtype("<f2"),
    pb.NumericArray.FLOAT32: np.dtype("<f4"),
    pb.NumericArray.FLOAT64: np.dtype("<f8"),
}
_DTYPE_IDS = {dtype.str: key for key, dtype in _DTYPES.items()}


@dataclass(frozen=True)
class ArraySpec:
    """The dtype and shapes one NumericArray field admits; None is a free count."""

    dtype: np.dtype
    shapes: tuple[tuple[int | None, ...], ...]
    allow_mask: bool = True

    def check(self, value, name, mask=None):
        if value.dtype != self.dtype:
            raise ValueError(f"{name} must have dtype {self.dtype.name}, got {value.dtype.name}")
        if not any(_matches(value.shape, shape) for shape in self.shapes):
            expected = " or ".join(_describe(shape) for shape in self.shapes)
            raise ValueError(f"{name} must have shape {expected}, got {list(value.shape)}")
        if not self.allow_mask and mask is not None and np.any(mask):
            raise ValueError(f"{name} cannot contain missing elements")


def _matches(actual, expected):
    return len(actual) == len(expected) and all(
        want is None or have == want for have, want in zip(actual, expected, strict=True)
    )


def _describe(shape):
    return "[" + ",".join("*" if size is None else str(size) for size in shape) + "]"


def _spec(dtype, *shapes, allow_mask=True):
    return ArraySpec(np.dtype(dtype), shapes, allow_mask)


_F64, _I64 = "<f8", "<i8"
_ANNOTATIONS = {
    "positions": _spec(_F64, (None, 3)),
    "headings": _spec(_F64, (None,)),
    "velocities": _spec(_F64, (None, 2)),
    "accelerations": _spec(_F64, (None, 2)),
    "labels": _spec(_I64, (None,)),
    "source_label": _spec("<u4", (None,)),
    "orientations": _spec(_F64, (None, 4)),
}
# The wire contract of every NumericArray and ArrayRows field, keyed by the
# enclosing message. It mirrors the field comments in the Protobuf schema.
# Writers cast losslessly to these dtypes and readers reject anything else.
SPECS = {
    "T4Scene": {
        "timestamps_ns": _spec(_I64, (None,), allow_mask=False),
        "frame_indices": _spec(_I64, (None,), allow_mask=False),
        "goal_poses_3d": _spec(_F64, (None, 4, 4)),
        "start_poses_3d": _spec(_F64, (None, 4, 4)),
    },
    "EgoSequence": {
        "velocities_3d": _spec(_F64, (None, 3)),
        "accelerations_3d": _spec(_F64, (None, 3)),
        "angular_velocities_3d": _spec(_F64, (None, 3)),
        "position_covariances_3d": _spec(_F64, (None, 3, 3)),
        "available": _spec("?", (None,), allow_mask=False),
        "tire_steering_angles": _spec(_F64, (None,)),
        "steering_wheel_angles": _spec(_F64, (None,)),
        "turn_indicators": _spec(_I64, (None,)),
        "poses_3d": _spec(_F64, (None, 4, 4)),
        **{
            name + "_timestamps_ns": _spec(_I64, (None,))
            for name in (
                "odometry",
                "acceleration",
                "tire_steering",
                "steering_wheel",
                "turn_indicator",
            )
        },
    },
    "BoxObjects": {**_ANNOTATIONS, "dimensions": _spec(_F64, (None, 3))},
    "CylinderObjects": {**_ANNOTATIONS, "dimensions": _spec(_F64, (None, 3))},
    "PolygonObjects": {
        **_ANNOTATIONS,
        "vertices": _spec(_F64, (None, 2), allow_mask=False),
        "offsets": _spec(_I64, (None,), allow_mask=False),
        "footprint_available": _spec("?", (None,), allow_mask=False),
        "heights": _spec(_F64, (None,)),
    },
    "ObjectSequence": {
        "timestamps_ns": _spec(_I64, (None,)),
        **{
            name + "_offsets": _spec(_I64, (None,), allow_mask=False)
            for name in ("box", "cylinder", "polygon")
        },
        "available": _spec("?", (None,), allow_mask=False),
    },
    "RouteSequence": {"indices": _spec(_I64, (None,), allow_mask=False)},
    "TrafficLights": {
        **{
            name: _spec(_I64, (None,), allow_mask=False)
            for name in ("group_ids", "element_offsets")
        },
        **{
            name: _spec(_I64, (None,))
            for name in (
                "element_colors",
                "element_shapes",
                "element_statuses",
                "element_timestamps_ns",
            )
        },
        "element_confidences": _spec(_F64, (None,)),
    },
    "TrafficLightSequence": {
        "group_offsets": _spec(_I64, (None,), allow_mask=False),
        "available": _spec("?", (None,), allow_mask=False),
        "timestamps_ns": _spec(_I64, (None,)),
    },
    "Camera": {
        "image": _spec("u1", (None, None, 3)),
        "distortion": _spec(_F64, (None,)),
    },
    "Lidar": {"lidar_pc": _spec("<f4", (None, 5))},
    **{
        kind: {
            "label_probabilities": _spec(_F64, (None,)),
            "existence_probabilities": _spec(_F64, (None,)),
        }
        for kind in ("BoxDetections", "CylinderDetections", "PolygonDetections")
    },
    "PlanningOutput": {
        "poses": _spec(_F64, (None, None, 3), allow_mask=False),
        "scores": _spec(_F64, (None,), allow_mask=False),
        "longitudinal_velocity_mps": _spec(_F64, (None, None), allow_mask=False),
        "acceleration_mps2": _spec(_F64, (None, None), allow_mask=False),
        "front_wheel_angle_rad": _spec(_F64, (None, None), allow_mask=False),
    },
}


def spec_for(message, name):
    """The contract of field ``name`` of protobuf ``message`` (a message or descriptor)."""
    descriptor = getattr(message, "DESCRIPTOR", message)
    return SPECS[descriptor.name][name]


def array_to_proto(value, spec=None, name="array"):
    """Normalize numeric arrays to C-order little-endian bytes (copies).

    With ``spec`` the array is cast losslessly to the field's dtype and its shape
    is checked; without it the source dtype is kept.
    """
    data = np.asarray(value)
    mask = np.ma.getmaskarray(value) if np.ma.isMaskedArray(value) else None
    if mask is not None:
        data = np.where(mask, np.zeros((), dtype=data.dtype), data)
    if spec is not None:
        data = cast_numeric(data, spec.dtype, name)
        spec.check(data, name, mask)
    dtype = data.dtype.newbyteorder("<")
    if dtype.str not in _DTYPE_IDS:
        raise ValueError(f"unsupported numeric dtype: {data.dtype}")
    # NumPy treats any nonzero storage byte as true. The wire allows only 0 and 1.
    payload = data.astype(np.uint8 if dtype.kind == "b" else dtype, copy=False)
    result = pb.NumericArray(
        dtype=_DTYPE_IDS[dtype.str],
        shape=data.shape,
        data=payload.tobytes(order="C"),
    )
    if mask is not None:
        result.mask = mask.astype(np.uint8).tobytes(order="C")
    return result


def array_from_proto(value, spec=None, name="array"):
    """Return read-only arrays backed by decoded bytes; no zero-copy wire claim.

    With ``spec`` any other dtype or shape than the field's contract is rejected.
    """
    if value.dtype not in _DTYPES:
        raise ValueError("unsupported numeric dtype")
    dtype = _DTYPES[value.dtype]
    shape = tuple(value.shape)
    count = math.prod(shape)
    payload = value.data
    if len(payload) != count * dtype.itemsize:
        raise ValueError("array byte length does not match shape and dtype")
    if dtype.kind == "b" and np.any(np.frombuffer(payload, dtype=np.uint8) > 1):
        raise ValueError("boolean data must contain only 0 or 1")
    data = np.frombuffer(payload, dtype=dtype).reshape(shape)
    mask = None
    if value.HasField("mask"):
        mask_bytes = value.mask
        if len(mask_bytes) != count or np.any(np.frombuffer(mask_bytes, dtype=np.uint8) > 1):
            raise ValueError("mask must have one 0/1 byte per array element")
        mask = np.frombuffer(mask_bytes, dtype=np.bool_).reshape(shape)
    if spec is not None:
        spec.check(data, name, mask)
    return data if mask is None else np.ma.MaskedArray(data, mask=mask, copy=False)


# Message types that carry one ndarray: a NumericArray or a fixed-size message.
NUMERIC_KINDS = frozenset({"NumericArray", *FIXED})


def write_numeric(target, name, value):
    """Encode ``value`` into field ``name``, whose type is one of NUMERIC_KINDS."""
    kind = target.DESCRIPTOR.fields_by_name[name].message_type.name
    label = f"{target.DESCRIPTOR.name}.{name}"
    if kind == "NumericArray":
        getattr(target, name).CopyFrom(array_to_proto(value, spec_for(target, name), label))
    elif kind in FIXED:
        dest = getattr(target, name)
        dest.SetInParent()
        FIXED[kind][0](value, dest, label)
    else:
        raise ValueError(f"{label} is not a numeric field")


def read_numeric(owner, field, value):
    """Decode field ``field`` of message ``owner``, whose type is one of NUMERIC_KINDS."""
    kind = field.message_type.name
    label = f"{owner.DESCRIPTOR.name}.{field.name}"
    if kind == "NumericArray":
        return array_from_proto(value, spec_for(owner, field.name), label)
    if kind in FIXED:
        return FIXED[kind][1](value, label)
    raise ValueError(f"{label} is not a numeric field")
