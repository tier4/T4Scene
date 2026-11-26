"""Public Python API and transport for the native ML-Planner input builder."""

from __future__ import annotations

import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import numpy as np
from t4scene import T4Scene
from t4scene.data.array_ops import is_tensor
from t4scene.data.ego import EgoSequence
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore

from ._contract import INPUT_NAMES

if TYPE_CHECKING:
    from torch import Tensor

Backend = Literal["torch", "numpy"]
TrafficLightFuture = Literal["infer", "recorded"]

# Keep the native argument order and the explicit autograd inputs aligned.
EGO_FIELDS = ("poses_3d", "velocities_3d", "angular_velocities_3d", "tire_steering_angles")


@lru_cache(maxsize=1)
def _native():
    try:
        import _t4scene_ml_planner_native
    except ImportError as exc:
        raise ImportError(
            "The ML-Planner Python adapter needs the installed native binding. "
            "Build the T4Scene extension with -DT4SCENE_ML_PLANNER_WITH_NATIVE=ON "
            "and source its install environment."
        ) from exc
    return _t4scene_ml_planner_native


@dataclass(frozen=True, slots=True)
class SceneInput:
    """One set of unbatched model tensors and their selected track IDs."""

    tensors: dict[str, np.ndarray | Tensor]
    selected_track_ids: tuple[str, ...]
    ego_to_map: np.ndarray | Tensor


@dataclass(frozen=True, slots=True)
class MapContext:
    """Native feature geometry for an immutable Lanelet2 map, excluding registration."""

    _map: object
    _resources: MapResourceStore
    _builder: object


def prepare_map(map_data: MapData) -> MapContext:
    """Prepare immutable map geometry for reuse by multiple Scene windows."""
    if not isinstance(map_data, MapData):
        raise ValueError("prepare_map requires a T4Scene MapData with loaded Lanelet2 geometry")
    resources = MapResourceStore(max_maps=1)
    resource = resources.export_map(map_data)
    return MapContext(
        map_data.lanelet_map,
        resources,
        _native().SceneInputBuilder(resource.SerializeToString()),
    )


def _array_transport(value, dtype=np.float64):
    if value is None:
        return None
    mask = None
    if is_tensor(value):
        # This explicit CPU copy is the differentiable transport boundary.
        # The custom autograd node restores each input's original device and dtype.
        import torch

        if not value.is_floating_point():
            raise TypeError("Torch ego state columns must have floating-point dtype")
        torch_dtype = torch.float32 if dtype == np.float32 else torch.float64
        value = (
            value.detach().to(device="cpu", dtype=torch_dtype).contiguous().resolve_neg().numpy()
        )
    elif np.ma.isMaskedArray(value):
        mask = np.ascontiguousarray(np.ma.getmaskarray(value), dtype=np.uint8)
        value = value.filled(0)
    return np.ascontiguousarray(value, dtype=dtype), mask


def _mode(value: TrafficLightFuture):
    if value == "infer":
        return _native().TrafficLightFuture.INFER
    if value == "recorded":
        return _native().TrafficLightFuture.RECORDED
    raise ValueError("traffic_light_future must be 'infer' or 'recorded'")


def _numpy_result(result):
    return SceneInput(
        {name: result["tensors"][name] for name in INPUT_NAMES},
        tuple(result["selected_track_ids"]),
        result["ego_to_map"],
    )


@dataclass(frozen=True, slots=True)
class PreparedScene:
    """Fixed observation window snapshot with replaceable continuous ego columns.

    To change a map registration, route, availability mask, actor, signal,
    goal, time grid or ego shape, prepare a new window. The four continuous ego
    columns may be supplied from a live Torch graph on every call.
    """

    _window: object
    _fixed_grad_fields: tuple[str, ...]

    def build_inputs(
        self,
        ego: EgoSequence,
        *,
        backend: Backend = "torch",
        traffic_light_future: TrafficLightFuture = "infer",
        traffic_light_timeout_s: float = 0.2,
        normalize: bool = True,
    ) -> SceneInput:
        """Read only the continuous columns of ego and evaluate the saved window."""
        columns = tuple(getattr(ego, name) for name in EGO_FIELDS)
        options = (_mode(traffic_light_future), traffic_light_timeout_s, normalize)
        if backend == "numpy":
            return _numpy_result(
                self._window.build_ego(
                    tuple(_array_transport(value) for value in columns), *options
                )
            )
        if backend == "torch":
            from ._autograd import build_torch_inputs

            return build_torch_inputs(self._window, columns, options, self._fixed_grad_fields)
        raise ValueError("backend must be 'torch' or 'numpy'")


def _fixed_grad_fields(scene: T4Scene) -> tuple[str, ...]:
    # List only continuous, consumed values kept fixed by this adapter.
    # No recursive traversal of map resources, masks, cameras or model data.
    if "torch" not in sys.modules:
        return ()
    fields = {
        "goal_poses_3d": scene.goal_poses_3d,
        "global_origin_3d": scene.global_origin_3d,
        "map.global_origin": scene.map.global_origin,
        "map.global_origin_3d": scene.map.global_origin_3d,
    }
    if scene.ego.shape is not None:
        for name in ("base_link_to_front", "length", "width", "wheel_base"):
            fields[f"ego.shape.{name}"] = getattr(scene.ego.shape, name)
    if scene.annotations is not None:
        for name, group in scene.annotations.values.iter_groups():
            for key in ("positions", "orientations", "dimensions"):
                fields[f"annotations.{name}.{key}"] = getattr(group, key, None)
    return tuple(key for key, value in fields.items() if is_tensor(value) and value.requires_grad)


def prepare_scene(scene: T4Scene, *, map_context: MapContext | None = None) -> PreparedScene:
    """Copy the fixed portion of a Scene window into native storage once.

    The four live ego columns are omitted from the snapshot. Observations not
    consumed by this adapter (camera, lidar and model data) are not copied.
    """
    if not isinstance(scene.map, MapData) or scene.ego is None:
        raise ValueError("T4Scene requires a loaded Lanelet2 map and ego history")
    if map_context is None:
        map_context = prepare_map(scene.map)
    elif map_context._map is not scene.map.lanelet_map:
        raise ValueError("MapContext was prepared for a different Lanelet2 map")
    fixed_ego = replace(scene.ego, **dict.fromkeys(EGO_FIELDS))
    fixed = replace(scene, ego=fixed_ego, cameras=None, lidar=None, model_data=None)
    payload = fixed.to_proto(map_resources=map_context._resources, validate=False)
    return PreparedScene(
        map_context._builder.prepare_scene(payload.SerializeToString()), _fixed_grad_fields(scene)
    )


def build_inputs(
    scene: T4Scene,
    *,
    map_context: MapContext | None = None,
    backend: Backend = "torch",
    traffic_light_future: TrafficLightFuture = "infer",
    traffic_light_timeout_s: float = 0.2,
    normalize: bool = True,
) -> SceneInput:
    """Build one ML-Planner window through the shared native forward pass.

    Only the four continuous ego columns accept Torch gradients. All other
    Scene fields are fixed inputs. With `backend="numpy"` no tape is recorded.
    """
    prepared = prepare_scene(scene, map_context=map_context)
    assert scene.ego is not None  # checked by prepare_scene
    return prepared.build_inputs(
        scene.ego,
        backend=backend,
        traffic_light_future=traffic_light_future,
        traffic_light_timeout_s=traffic_light_timeout_s,
        normalize=normalize,
    )
