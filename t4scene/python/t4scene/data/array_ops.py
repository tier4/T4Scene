"""Array conversion, validation and optional columns for NumPy and Torch records."""

from __future__ import annotations

import importlib
import sys
from copy import copy
from dataclasses import fields, is_dataclass
from functools import wraps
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


def validate_origin(value: Array | None) -> None:
    validate_shape(value, (4,), "global_origin")
    if value is not None:
        if array_mask(value).any() or not np.isfinite(value).all():
            raise ValueError("global_origin must be fully known and finite")
        if not np.isclose(float(value[2]) ** 2 + float(value[3]) ** 2, 1.0):
            raise ValueError("global_origin must contain a unit cos/sin heading")


def validate_planar_goal_poses(value: Array | None) -> None:
    if value is None:
        return
    values = np.asarray(value)
    known = ~array_mask(value)
    if values.dtype.kind not in "biuf" or not np.isfinite(values[known]).all():
        raise ValueError("goal_poses must contain finite numeric values or masks")
    with np.errstate(over="ignore"):
        headings = values[known[:, 2:].all(axis=1), 2:].astype(np.float64, copy=False)
        lengths = np.hypot(headings[:, 0], headings[:, 1])
    if not np.isclose(lengths, 1.0, rtol=1e-5, atol=1e-8).all():
        raise ValueError("goal_poses must contain unit cos/sin headings where known")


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


def validate_snapshot(method):
    """Run existing physical validators on a detached CPU view, preserving live arrays.

    Validation is an explicit synchronization boundary, not a differentiable
    operation. Call at construction/preflight rather than inside a GPU hot loop.
    """

    @wraps(method)
    def checked(self, *args, **kwargs):
        if contains_tensor(self):
            model_data = getattr(self, "model_data", None)
            if model_data is not None:
                from .model_data import validate_model_data

                validate_model_data(model_data)
            snapshot = to_numpy(self, detach=True, copy_arrays=False)
            return method(snapshot, *args, **kwargs)
        return method(self, *args, **kwargs)

    return checked


def _map(value, convert):
    if isinstance(value, np.ndarray) or is_tensor(value):
        return convert(value)
    if is_dataclass(value) and not isinstance(value, type):
        # Copy the wrapper without running constructors or coercing its arrays.
        result = copy(value)
        for field in fields(value):
            object.__setattr__(result, field.name, _map(getattr(value, field.name), convert))
        return result
    if isinstance(value, dict):
        return {key: _map(item, convert) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_map(item, convert) for item in value)
    if isinstance(value, list):
        return [_map(item, convert) for item in value]
    return value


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

    def convert(array):
        if np.ma.isMaskedArray(array):
            if np.ma.getmaskarray(array).any():
                if masked == "reject":
                    raise ValueError("masked NumPy entries require an explicit availability policy")
                return array
            array = array.data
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

    return _map(value, convert)


def to_numpy(value, *, detach=False, copy_arrays=True):
    """Export a record; require explicit detach=True for tensors requiring gradients.

    By default the exported arrays are independent snapshots. Native resource
    objects are shared. bfloat16 tensors export as float32 because NumPy has no
    matching dtype. This conversion does not mutate the live graph or record.
    """

    def convert(array):
        if is_tensor(array):
            if array.requires_grad and not detach:
                raise ValueError("exporting a differentiable tensor requires detach=True")
            tensor = array.detach() if detach else array
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.float()
            array = tensor.cpu().resolve_conj().resolve_neg().numpy()
        return array.copy() if copy_arrays else array

    return _map(value, convert)


def detach(value):
    """Return new wrappers with detached tensors; storage is still shared."""
    return _map(value, lambda array: array.detach() if is_tensor(array) else array)


def contains_tensor(value):
    if is_tensor(value):
        return True
    if isinstance(value, np.ndarray):
        return False
    if is_dataclass(value) and not isinstance(value, type):
        return any(contains_tensor(getattr(value, field.name)) for field in fields(value))
    if isinstance(value, dict):
        return any(contains_tensor(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(contains_tensor(item) for item in value)
    return False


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
