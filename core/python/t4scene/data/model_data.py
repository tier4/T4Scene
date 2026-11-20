"""Model-owned arrays and strings; field semantics belong to each consumer."""

from typing import TypeAlias

import numpy as np

from .array_ops import Array, is_tensor, torch

ModelDataValue: TypeAlias = Array | str
ModelData: TypeAlias = dict[str, ModelDataValue]


def validate_model_data(data: ModelData) -> None:
    """Check the shared container, without interpreting model-specific keys.

    Arrays may be NumPy, masked NumPy or ordinary dense Torch tensors, including
    tensors with gradients. Validation inspects metadata without moving tensors
    or changing their graphs. Scalar values use zero-dimensional arrays. Shapes
    and finite-value requirements belong to consumers. Bfloat16 computation is
    accepted; wire snapshots widen its values exactly to float32.
    """
    if not isinstance(data, dict):
        raise ValueError("model_data must be a dictionary")
    for key, value in data.items():
        if not isinstance(key, str):
            raise ValueError("model_data keys must be strings")
        if isinstance(value, str):
            continue
        if is_tensor(value):
            if (
                value.is_nested
                or value.layout != torch.strided
                or value.device.type == "meta"
                or value.is_quantized
            ):
                raise ValueError(f"model_data[{key!r}] requires a dense tensor with stored values")
            supported = {
                getattr(torch, name, None)
                for name in (
                    "bool",
                    "uint8",
                    "uint16",
                    "uint32",
                    "uint64",
                    "int8",
                    "int16",
                    "int32",
                    "int64",
                    "float16",
                    "bfloat16",
                    "float32",
                    "float64",
                )
            }
            if value.dtype not in supported:
                raise ValueError(f"model_data[{key!r}] has unsupported dtype {value.dtype}")
            continue
        if not isinstance(value, np.ndarray):
            raise ValueError(f"model_data[{key!r}] must be a numeric Array or string")
        dtype = value.dtype
        allowed = (
            (dtype.kind == "b" and dtype.itemsize == 1)
            or (dtype.kind in "iu" and dtype.itemsize in (1, 2, 4, 8))
            or (dtype.kind == "f" and dtype.itemsize in (2, 4, 8))
        )
        if not allowed:
            raise ValueError(f"model_data[{key!r}] has unsupported dtype {dtype}")
