"""Regenerate test fixtures with the installed, pre-migration Universe adapter."""

from pathlib import Path

import numpy as np
from autoware_ml_planner_preprocessing import SceneInputBuilder, TrafficLightFuture
from scene_cases import CASE_NAMES, make_scene
from t4scene.protobuf import MapResourceStore

MODES = ("infer", "recorded")
FIXTURES = Path(__file__).parent / "fixtures"


def encode(scene):
    store = MapResourceStore()
    resource = store.export_map(scene.map)
    return resource, scene.to_proto(map_resources=store)


def mode_key(mode, normalize):
    return f"{mode}_{'normalized' if normalize else 'raw'}"


def capture():
    for case in CASE_NAMES:
        resource, payload = encode(make_scene(case))
        builder = SceneInputBuilder(resource.SerializeToString())
        outputs = {}
        for mode in MODES:
            for normalize in (False, True):
                result = builder.build(
                    payload.SerializeToString(),
                    getattr(TrafficLightFuture, mode.upper()),
                    0.2,
                    normalize,
                )
                prefix = mode_key(mode, normalize)
                for name, values in result["tensors"].items():
                    outputs[f"{prefix}/{name}"] = values
                outputs[f"{prefix}/selected_track_ids"] = np.array(
                    result["selected_track_ids"], dtype=str
                )
                outputs[f"{prefix}/ego_to_map"] = result["ego_to_map"]
        np.savez_compressed(FIXTURES / f"{case}.npz", **dict(sorted(outputs.items())))


if __name__ == "__main__":
    capture()
