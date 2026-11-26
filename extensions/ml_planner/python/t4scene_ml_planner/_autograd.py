"""PyTorch bridge for the native ego-input vector-Jacobian product."""

from __future__ import annotations

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from ._adapter import SceneInput, _array_transport
from ._contract import INPUT_NAMES

_DIFFERENTIABLE = frozenset(
    (
        "ego_agent_past",
        "neighbor_agents_past",
        "lanes",
        "route_waypoints",
        "intersection_area",
        "stop_lines",
        "road_borders",
        "goal_pose",
    )
)
_DIFF_INDICES = tuple(i for i, name in enumerate(INPUT_NAMES) if name in _DIFFERENTIABLE)


def _torch_result(result, device):
    values = tuple(torch.from_numpy(result["tensors"][name]).to(device) for name in INPUT_NAMES)
    return (
        *values,
        torch.from_numpy(result["ego_to_map"]).to(device),
        tuple(result["selected_track_ids"]),
    )


def _torch_device(values):
    devices = {
        value.device
        for value in values
        if isinstance(value, torch.Tensor) and value.device.type != "cpu"
    }
    if len(devices) > 1:
        raise ValueError("ML-Planner ego fields must be on a single accelerator device")
    return next(iter(devices), torch.device("cpu"))


class _BuildInputs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, window, constant_columns, options, device, poses, velocity, angular, steering):
        values = (poses, velocity, angular, steering)
        columns = tuple(
            freeze if arg is None else _array_transport(arg)
            for arg, freeze in zip(values, constant_columns, strict=True)
        )
        result, ctx.tape = window.build_ego(columns, *options, trace=True)
        ctx.window = window
        output = _torch_result(result, device)
        ctx.mark_non_differentiable(
            *[value for i, value in enumerate(output[:-2]) if i not in _DIFF_INDICES]
        )
        ctx.set_materialize_grads(False)
        ctx.inputs = tuple(
            (value.shape, value.dtype, value.device) if value is not None else None
            for value in values
        )
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, *incoming):
        tensors = {
            INPUT_NAMES[i]: _array_transport(incoming[i], dtype=np.float32)[0]
            for i in _DIFF_INDICES
            if incoming[i] is not None
        }
        ego_to_map = _array_transport(incoming[-2])
        gradients = ctx.tape.backward(tensors, None if ego_to_map is None else ego_to_map[0])
        result = []
        for needs_grad, spec, grad in zip(
            ctx.needs_input_grad[4:], ctx.inputs, gradients, strict=True
        ):
            if not needs_grad or spec is None:
                result.append(None)
            else:
                shape, dtype, device = spec
                result.append(torch.from_numpy(grad).reshape(shape).to(device=device, dtype=dtype))
        return None, None, None, None, *result


def build_torch_inputs(window, columns, options, fixed_grad_fields):
    if torch.is_grad_enabled() and fixed_grad_fields:
        fields = ", ".join(fixed_grad_fields)
        raise ValueError(f"ML-Planner does not differentiate these fixed Scene fields: {fields}")
    device = _torch_device(columns)
    args = tuple(value if isinstance(value, torch.Tensor) else None for value in columns)
    if torch.is_grad_enabled() and any(arg is not None and arg.requires_grad for arg in args):
        static = tuple(
            _array_transport(value) if arg is None else None
            for value, arg in zip(columns, args, strict=True)
        )
        output = _BuildInputs.apply(window, static, options, device, *args)
    else:
        output = _torch_result(
            window.build_ego(tuple(_array_transport(value) for value in columns), *options), device
        )
    return SceneInput(dict(zip(INPUT_NAMES, output[:-2], strict=True)), output[-1], output[-2])
