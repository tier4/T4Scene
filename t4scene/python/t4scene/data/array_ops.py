"""Array conversion, validation and optional columns for NumPy and Torch records."""

from __future__ import annotations

import importlib
import sys
import threading
from contextlib import nullcontext
from copy import copy
from dataclasses import fields, is_dataclass
from functools import partial, wraps
from typing import TYPE_CHECKING, ForwardRef, Sequence, TypeAlias, Union

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    import torch
    from torch import Tensor
    from typing_extensions import TypeIs


def is_tensor(value: object) -> TypeIs[Tensor]:
    module = sys.modules.get("torch")
    return module is not None and isinstance(value, module.Tensor)


class _LazyTorch:
    def __getattr__(self, name):
        return getattr(importlib.import_module("torch"), name)


if not TYPE_CHECKING:
    torch = _LazyTorch()

if TYPE_CHECKING:
    Array: TypeAlias = NDArray | np.ma.MaskedArray | torch.Tensor
else:
    Array = Union[NDArray, np.ma.MaskedArray, ForwardRef("torch.Tensor", module=__name__)]


def validate_shape(value: Array | None, shape: tuple[int, ...], name: str) -> None:
    if (
        value is not None
        and (tuple(value.shape) if hasattr(value, "shape") else np.shape(value)) != shape
    ):
        raise ValueError(f"{name} must have shape {shape}")


def planar_origin(value, name="origin"):
    value = value if is_tensor(value) else np.asanyarray(value)
    validate_shape(value, (3,), name)
    ops = torch if is_tensor(value) else np
    real = not value.is_complex() if is_tensor(value) else value.dtype.kind in "biuf"
    if not real:
        raise ValueError(f"{name} must contain real x, y and yaw")
    if (np.ma.isMaskedArray(value) and np.ma.getmaskarray(value).any()) or not ops.isfinite(
        value
    ).all():
        raise ValueError(f"{name} must contain known finite x, y and yaw")
    return value


def world_geometry(value):
    """World transforms and anchors use at least float64 before any arithmetic."""
    if is_tensor(value):
        device = "cpu" if value.device.type == "mps" else value.device
        return value.to(device=device, dtype=torch.float64)
    value = np.asanyarray(value)
    return value.astype(np.result_type(value.dtype, np.float64), copy=False)


def geometry_array(value):
    """Use signed floating arithmetic and at least float32 for local geometry."""
    if is_tensor(value):
        if value.dtype in (torch.float64, torch.float32):
            return value
        return (
            value.float()
            if value.is_floating_point() or value.device.type == "mps"
            else value.double()
        )
    value = np.asanyarray(value)
    return value.astype(np.result_type(value.dtype, np.float32), copy=False)


def geometry_pair(left, right, *, promote=False):
    """Let NumPy promote operands. Torch matmul requires a shared device and dtype."""
    if not (is_tensor(left) or is_tensor(right)):
        return np.asanyarray(left), np.asanyarray(right)
    tensor = left if is_tensor(left) else right
    if any(np.ma.isMaskedArray(v) and np.ma.getmaskarray(v).any() for v in (left, right)):
        # A masked NumPy field has no dense Torch equivalent. An anchor with a
        # live graph cannot cross into NumPy implicitly.
        if tensor.requires_grad:
            raise ValueError(
                "masked NumPy geometry requires a fixed origin or explicit detach=True"
            )
        return tuple(to_numpy(v, copy_arrays=False) for v in (left, right))
    left = torch.as_tensor(left, device=tensor.device)
    if promote:
        right = torch.as_tensor(right, device=tensor.device)
        left = left.to(torch.promote_types(left.dtype, right.dtype))
    return left, torch.as_tensor(right, dtype=left.dtype, device=tensor.device)


def _without_autocast(device_type):
    is_available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    # Torch 2.1 predates the availability query and rejects other devices.
    can_autocast = (
        is_available(device_type)
        if is_available is not None
        else device_type in ("cpu", "cuda", "xpu", "ipu", "hpu", "xla")
    )
    return torch.autocast(device_type=device_type, enabled=False) if can_autocast else nullcontext()


def rigid_matmul(left, right):
    if is_tensor(left):
        # Keep coordinates and rotation blocks at their working precision.
        with _without_autocast(left.device.type):
            return left @ right
    return left @ right


def rotate_components(values, matrix):
    """Apply a shared or per-row rotation to vectors with optional component masks."""
    if np.ma.isMaskedArray(values) or np.ma.isMaskedArray(matrix):
        r = np.ma.filled(matrix, 0)
        missing = (np.ma.getmaskarray(values)[..., None, :] & (np.abs(r) > 1e-12)).any(axis=-1)
        missing |= np.ma.getmaskarray(matrix).any(axis=(-2, -1))[..., None]
        rotated = (r @ np.ma.filled(values, 0)[..., None])[..., 0]
        return np.ma.array(rotated, mask=missing)
    if matrix.ndim == 2:
        return rigid_matmul(values, matrix.T)
    return rigid_matmul(matrix, values[..., None])[..., 0]


def rigid_rotation_for_validation(rotation, name):
    if rotation.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values")
    if np.issubdtype(rotation.dtype, np.float16):
        return rotation.astype(np.float32)
    return rotation


def validate_transform(value: Array | None, name: str) -> None:
    if value is None:
        return
    validate_shape(value, (4, 4), name)
    if array_mask(value).any() or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a fully known finite rigid transform")
    matrix = np.asarray(value)
    rotation = rigid_rotation_for_validation(matrix[:3, :3], name)
    if not (
        np.allclose(matrix[3], [0, 0, 0, 1])
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        and np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6)
    ):
        raise ValueError(f"{name} must be a rigid transform")


def validate_transforms(value: Array | None, name: str) -> None:
    """Validate a column of optional rigid transforms without per-row objects."""
    if value is None:
        return
    if np.ndim(value) != 3 or np.shape(value)[1:] != (4, 4):
        raise ValueError(f"{name} must have shape [T,4,4]")
    mask = array_mask(value)
    missing = mask.all(axis=(1, 2))
    if np.any(mask.any(axis=(1, 2)) & ~missing):
        raise ValueError(f"{name} must be a fully known finite rigid transform")
    matrices = np.asarray(value)[~missing]
    if not np.isfinite(matrices).all():
        raise ValueError(f"{name} must be a fully known finite rigid transform")
    rotation = rigid_rotation_for_validation(matrices[:, :3, :3], name)
    if not (
        np.allclose(matrices[:, 3], [0, 0, 0, 1])
        and np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=1e-6)
        and np.all(np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6))
    ):
        raise ValueError(f"{name} must be a rigid transform")


def stack_optional(values, tail=()):
    """Stack known rows and mask missing observations."""
    known = [value for value in values if value is not None]
    if not known:
        return None
    if any(is_tensor(value) for value in known):
        if len(known) != len(values):
            raise ValueError("tensor row stacking requires explicit missing-row values and masks")
        tensor = next(value for value in known if is_tensor(value))
        if any(np.ma.isMaskedArray(value) and array_mask(value).any() for value in known):
            raise ValueError("cannot stack masked NumPy rows into a tensor")
        return torch.stack([torch.as_tensor(value, device=tensor.device) for value in known])
    if len(known) == len(values) and not any(np.ma.isMaskedArray(value) for value in known):
        return np.stack(known)
    dtype = np.result_type(*[np.asarray(value).dtype for value in known])
    rows = [np.ma.masked_all(tail, dtype=dtype) if value is None else value for value in values]
    return np.ma.stack(rows)


def slice_rows(value, selection):
    """Share a basic slice, protecting NumPy data and mask through this view."""
    result = value[selection]
    if isinstance(result, np.ndarray):
        result.flags.writeable = False
        if np.ma.isMaskedArray(result) and isinstance(result._mask, np.ndarray):
            result._mask.flags.writeable = False
    return result


def optional_row(value, index):
    if value is None:
        return None
    row = value[index]
    if np.ma.isMaskedArray(row) and np.ma.getmaskarray(row).all():
        return None
    if row is np.ma.masked:
        return None
    return row


def array_mask(value):
    """A full component mask; ordinary Torch tensors have no implicit missing values."""
    if is_tensor(value):
        return torch.zeros_like(value, dtype=torch.bool)
    return np.ma.getmaskarray(value)


def validate_source_ids(column):
    if is_tensor(column):
        column = to_numpy(column, detach=True, copy_arrays=False)
    ids = np.ma.asarray(column)
    if ids.dtype.kind not in "iu":
        raise ValueError("source_label must contain integer IDs")
    if np.can_cast(ids.dtype, np.uint32, casting="safe"):
        return
    known = ids.compressed() if np.ma.isMaskedArray(column) else np.asarray(column)
    if known.size and (int(known.min()) < 0 or int(known.max()) > np.iinfo(np.uint32).max):
        raise ValueError("source_label IDs must fit in uint32")


def concatenate_optional(rows, lengths):
    """Pack columns; tensor columns need explicit values for every nonempty row."""
    known = [row for row in rows if row is not None]
    tensor = next((row for row in known if is_tensor(row)), None)
    if tensor is not None:
        packed = []
        for row, length in zip(rows, lengths, strict=True):
            if row is None:
                if length:
                    raise ValueError("missing tensor rows require explicit values and availability")
                continue
            if np.ma.isMaskedArray(row):
                if np.ma.getmaskarray(row).any():
                    raise ValueError("masked tensor rows require explicit values and availability")
                row = row.data
            packed.append(torch.as_tensor(row, device=tensor.device))
        return torch.cat(packed)
    if len(known) == len(rows) and not any(np.ma.isMaskedArray(row) for row in known):
        return np.concatenate(known)
    tail = np.shape(known[0])[1:]
    dtype = np.result_type(*[np.asarray(row).dtype for row in known])
    return np.ma.concatenate(
        [
            np.ma.masked_all((length, *tail), dtype=dtype) if row is None else row
            for row, length in zip(rows, lengths, strict=True)
        ]
    )


class _Validating(threading.local):
    # The ids of the records an enclosing validator walked and found to hold no tensor, while it
    # runs; None outside validation.
    clean: frozenset[int] | None = None


_validating = _Validating()


def _check_finite_tensors(device, fields):
    # Stack matching views directly. Flattening each strided view first can
    # launch a separate copy kernel for every field.
    groups: dict[tuple[torch.Size, torch.dtype], list[Tensor]] = {}
    for _, value in fields:
        groups.setdefault((value.shape, value.dtype), []).append(value)
    with torch.no_grad(), _without_autocast(device.type):
        checks = []
        for group in groups.values():
            values = group[0] if len(group) == 1 else torch.stack(group)
            checks.append(torch.isfinite(values).all())
        # Read one verdict per device. Only failures need field diagnostics.
        valid = checks[0] if len(checks) == 1 else torch.stack(checks).all()
        if not valid:
            for name, value in fields:
                if not torch.isfinite(value).all():
                    raise ValueError(f"{name} must be known and finite")


def _validate_finite_floats(method, records, *args, **kwargs):
    fields: dict[torch.device, list[tuple[str, Tensor]]] = {}

    def check_float(value, name):
        if is_tensor(value):
            if not value.is_floating_point():
                raise ValueError(f"{name} must be floating point")
            fields.setdefault(value.device, []).append((name, value))
            return value.shape
        values = np.asarray(value)
        if values.dtype.kind != "f":
            raise ValueError(f"{name} must be floating point")
        if np.ma.is_masked(value) or not np.isfinite(values).all():
            raise ValueError(f"{name} must be known and finite")
        return values.shape

    result = method(records, check_float, *args, **kwargs)
    for device, group in fields.items():
        _check_finite_tensors(device, group)
    return result


def validate_snapshot(method=None, *, finite_floats=False):
    """Validate a detached CPU view, preserving live arrays.

    With finite_floats=True the validator receives a second argument,
    check_float(value, name). It returns the field shape and defers tensor
    finiteness checks until the validator returns. Use this only for records
    whose array constraints consist of shape, floating dtype and finiteness.

    Validation is an explicit synchronization boundary, not a differentiable
    operation. Call at construction/preflight rather than inside a GPU hot loop.
    """
    if method is None:
        return partial(validate_snapshot, finite_floats=finite_floats)

    @wraps(method)
    def checked(self, *args, **kwargs):
        if finite_floats:
            return _validate_finite_floats(method, self, *args, **kwargs)
        outer = _validating.clean
        # A nested validator on a part of a record an enclosing one already found tensor-free
        # skips the walk; any other record, inside a validator or not, is walked and snapshotted.
        if outer is not None and id(self) in outer:
            return method(self, *args, **kwargs)
        records: set[int] = set()
        if contains_tensor(self, records):
            model_data = getattr(self, "model_data", None)
            if model_data is not None:
                from .model_data import validate_model_data

                validate_model_data(model_data)
            self = to_numpy(self, detach=True, copy_arrays=False)
            records = set()
            contains_tensor(self, records)
        _validating.clean = frozenset(records) if outer is None else outer | records
        try:
            return method(self, *args, **kwargs)
        finally:
            _validating.clean = outer

    return checked


_PLAIN = frozenset({type(None), bool, int, float, str, bytes})


def _map_arrays(value, convert, field_name=None):
    if isinstance(value, np.ndarray) or is_tensor(value):
        return convert(value, field_name)
    if is_dataclass(value) and not isinstance(value, type):
        # Copy the wrapper without running constructors or coercing its arrays.
        result = copy(value)
        for field in fields(value):
            object.__setattr__(
                result, field.name, _map_arrays(getattr(value, field.name), convert, field.name)
            )
        return result
    if isinstance(value, dict):
        return {key: _map_item(item, convert) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map_item(item, convert) for item in value)
    if isinstance(value, list):
        return [_map_item(item, convert) for item in value]
    return value


def _map_item(item, convert):
    # Plain scalars (track IDs and the like) map to themselves.
    return item if type(item) in _PLAIN else _map_arrays(item, convert)


def to_torch(value, *, device=None, dtype=None, masked="preserve"):
    """Return new record wrappers with numeric arrays on the requested device.

    Only floating arrays adopt dtype. Existing tensor graphs are retained. String
    arrays and native resources remain unchanged. masked='preserve' keeps masked
    NumPy arrays (including their device-independent masks); 'reject' refuses any
    missing entries. Unmasked arrays, including model_data values, become tensors;
    model_data keys and string values keep their meaning and values.
    Arrays can share storage; consumers must not mutate borrowed records.
    """
    if masked not in {"preserve", "reject"}:
        raise ValueError("masked must be preserve or reject")
    if dtype is not None and not dtype.is_floating_point:
        raise ValueError("dtype must be a floating Torch dtype")

    def convert(array, field_name):
        if np.ma.isMaskedArray(array):
            if np.ma.getmaskarray(array).any():
                if masked == "reject":
                    raise ValueError("masked NumPy entries require an explicit availability policy")
                return array
            array = array.data
        if field_name == "source_label":
            if is_tensor(array):
                if array.dtype != torch.int64:
                    validate_source_ids(array)
                return array.to(device=device, dtype=torch.int64)
            validate_source_ids(array)
            array = array.astype(np.int64, copy=False)
        if isinstance(array, np.ndarray):
            if array.dtype.kind not in "biufc":
                return array
            if not array.dtype.isnative:
                array = array.astype(array.dtype.newbyteorder("="))
            elif not array.flags.writeable or any(stride < 0 for stride in array.strides):
                array = array.copy()
            array = torch.as_tensor(array)
        target = dtype if dtype is not None and array.is_floating_point() else array.dtype
        return array.to(device=device, dtype=target)

    return _map_arrays(value, convert)


def to_numpy(value, *, detach=False, copy_arrays=True):
    """Export a record; require explicit detach=True for tensors requiring gradients.

    By default the exported arrays are independent snapshots. Native resource
    objects are shared. bfloat16 tensors export as float32 because NumPy has no
    matching dtype. This conversion does not mutate the live graph or record.
    """

    def convert(array, _field_name):
        if is_tensor(array):
            if array.requires_grad and not detach:
                raise ValueError("exporting a differentiable tensor requires detach=True")
            tensor = array.detach() if detach else array
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            array = tensor.cpu().resolve_conj().resolve_neg().numpy()
        return array.copy() if copy_arrays else array

    return _map_arrays(value, convert)


def detach(value):
    """Return new wrappers with detached tensors; storage is still shared."""
    return _map_arrays(
        value, lambda array, _field_name: array.detach() if is_tensor(array) else array
    )


_LEAVES = frozenset({type(None), bool, int, float, str, bytes, np.ndarray, np.ma.MaskedArray})
_FIELD_NAMES: dict[type, tuple[str, ...]] = {}


def _dataclass_field_names(kind):
    names = _FIELD_NAMES.get(kind)
    if names is None:
        names = _FIELD_NAMES[kind] = tuple(field.name for field in fields(kind))
    return names


def _any_tensor(items, tensor_type, records):
    # The one place a leaf is recognised, so scalars and arrays cost no call.
    return any(
        type(item) not in _LEAVES and _contains_tensor(item, tensor_type, records) for item in items
    )


def _contains_tensor(value, tensor_type, records):
    """Whether a non-leaf ``value`` holds a tensor, adding the id of each record walked to ``records``."""
    if isinstance(value, tensor_type):
        return True
    if isinstance(value, np.ndarray):
        return False
    if is_dataclass(value) and not isinstance(value, type):
        records.add(id(value))
        return _any_tensor(
            (getattr(value, name) for name in _dataclass_field_names(type(value))),
            tensor_type,
            records,
        )
    if isinstance(value, dict):
        return _any_tensor(value.values(), tensor_type, records)
    if isinstance(value, (tuple, list)):
        return _any_tensor(value, tensor_type, records)
    return False


def contains_tensor(value, records: set[int] | None = None):
    """Whether ``value`` holds a tensor; ``records`` collects the id of every record walked (all of
    them when it holds none)."""
    module = sys.modules.get("torch")
    # Without an imported torch no Tensor can exist, so there is nothing to walk.
    if module is None:
        return False
    return _any_tensor((value,), module.Tensor, set() if records is None else records)


def validate_offsets(offsets, size: int) -> np.ndarray:
    """Return integer [T+1] row boundaries spanning exactly [0, size]."""
    edges = np.asarray(offsets)
    if (
        edges.ndim != 1
        or not len(edges)
        or edges.dtype.kind not in "iu"
        or np.ma.getmaskarray(offsets).any()
        or edges[0] != 0
        or edges[-1] != size
        or np.any(edges[1:] < edges[:-1])
    ):
        raise ValueError("offsets must be increasing integer boundaries from 0 to len(values)")
    return edges.astype(np.int64, copy=False)
