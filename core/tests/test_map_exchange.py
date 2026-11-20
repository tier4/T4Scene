"""Exchange a native map between Python and C++."""

import os
import subprocess

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore, t4_scene_pb2 as pb


def test_python_cpp_native_map_exchange(tmp_path, native_road):
    binary = os.environ.get("T4SCENE_MAP_EXCHANGE")
    if not binary:
        pytest.skip("requires installed C++ Lanelet2 codec")
    scene = T4Scene(
        SceneMetadata("road"),
        np.array([10, 20]),
        0,
        map=MapData(native_road, scope="full", has_elevation=True),
    )
    sender = MapResourceStore()
    resource = sender.export_map(scene.map)
    message = scene.to_proto(map_resources=sender)
    paths = [tmp_path / name for name in ("map.pb", "scene.pb", "cpp_map.pb", "cpp_scene.pb")]
    paths[0].write_bytes(resource.SerializeToString())
    paths[1].write_bytes(message.SerializeToString())
    subprocess.run([binary, *paths], check=True)
    receiver = MapResourceStore()
    receiver.register(pb.MapResource.FromString(paths[2].read_bytes()))
    result = T4Scene.from_proto(
        pb.T4Scene.FromString(paths[3].read_bytes()), map_resources=receiver
    )
    lane = result.map.lanelet_map.laneletLayer[20]
    assert [reg.id for reg in lane.regulatoryElements] == [30]
    assert [(p.id, p.x, p.y, p.z) for p in lane.centerline] == [
        (5, 100, 100, 3),
        (6, 120, 100.5, 3),
    ]
