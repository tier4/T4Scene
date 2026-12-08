"""Fixed-size wire messages: poses, rigid transforms, 3-vectors and 3x3 matrices."""

import numpy as np

_VECTOR3 = ("x", "y", "z")
_MATRIX3X3 = tuple(f"m{row}{column}" for row in range(3) for column in range(3))
_BOTTOM_ROW = np.array([0.0, 0.0, 0.0, 1.0])


def cast_numeric(data, dtype, name):
    """Cast numeric values only when the target dtype preserves them exactly."""
    if data.dtype == dtype:
        return data
    if not data.size:
        return data.astype(dtype)
    if data.dtype.kind in "iu" and (dtype.kind == "i" or dtype == np.dtype("<u4")):
        # Integer IDs may change width or signedness when every value fits.
        limits = np.iinfo(dtype)
        if int(data.min()) < limits.min or int(data.max()) > limits.max:
            raise ValueError(f"{name} has values outside {dtype.name}")
        return data.astype(dtype)
    if np.can_cast(data.dtype, dtype, "safe"):
        converted = data.astype(dtype)
        if (
            data.dtype.kind in "iu"
            and dtype.kind == "f"
            and np.iinfo(data.dtype).bits > np.finfo(dtype).nmant + 1
            and any(
                int(before) != float(after)
                for before, after in zip(data.flat, converted.flat, strict=True)
            )
        ):
            raise ValueError(
                f"{name} cannot be stored as {dtype.name} without loss ({data.dtype.name})"
            )
        return converted
    if data.dtype.kind == dtype.kind == "f":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            converted = data.astype(dtype)
        if np.array_equal(data, converted, equal_nan=True):
            return converted
    raise ValueError(f"{name} cannot be stored as {dtype.name} without loss ({data.dtype.name})")


def _known(value, shape, name):
    if np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any():
        raise ValueError(f"{name} is a fixed-size value and cannot carry masked elements")
    data = np.asarray(value)
    if data.shape != shape:
        raise ValueError(f"{name} must have shape {list(shape)}")
    if data.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be numeric")
    return cast_numeric(data, np.dtype(np.float64), name)


def _set(target, names, values):
    for field, item in zip(names, values.ravel(), strict=True):
        setattr(target, field, float(item))


def _get(message, names, shape):
    values = np.array([getattr(message, field) for field in names], dtype=np.float64)
    values = values.reshape(shape)
    values.flags.writeable = False
    return values


def _write_planar(value, target, name):
    x, y, yaw = _known(value, (3,), name)
    target.x, target.y = x, y
    target.cos_yaw, target.sin_yaw = np.cos(yaw), np.sin(yaw)


def _read_planar(message, name):
    c, s = message.cos_yaw, message.sin_yaw
    if not np.isclose(c * c + s * s, 1.0):
        raise ValueError(f"{name} requires a unit heading")
    pose = np.array([message.x, message.y, np.arctan2(s, c)])
    pose.flags.writeable = False
    return pose


def _write_rigid(value, target, name):
    data = _known(value, (4, 4), name)
    if not np.allclose(data[3], _BOTTOM_ROW):
        raise ValueError(f"{name} must be a rigid transform with bottom row [0,0,0,1]")
    _set(target.rotation, _MATRIX3X3, data[:3, :3])
    _set(target.translation, _VECTOR3, data[:3, 3])


def _read_rigid(message, name):
    for part in ("rotation", "translation"):
        if not message.HasField(part):
            raise ValueError(f"{name} is missing its {part}")
    data = np.eye(4)
    data[:3, :3] = _get(message.rotation, _MATRIX3X3, (3, 3))
    data[:3, 3] = _get(message.translation, _VECTOR3, (3,))
    data.flags.writeable = False
    return data


# Message type name -> (write(value, target, name), read(message, name)).
FIXED = {
    "Vector3": (
        lambda value, target, name: _set(target, _VECTOR3, _known(value, (3,), name)),
        lambda message, name: _get(message, _VECTOR3, (3,)),
    ),
    "Matrix3x3": (
        lambda value, target, name: _set(target, _MATRIX3X3, _known(value, (3, 3), name)),
        lambda message, name: _get(message, _MATRIX3X3, (3, 3)),
    ),
    "Pose2D": (_write_planar, _read_planar),
    "RigidTransform3D": (_write_rigid, _read_rigid),
}
