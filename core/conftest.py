# Scene slicing fixture extracted from tier4/e2e-devkit eff9d2391332f3e96c8d3c42293e5e19a8cf9298.
"""Shared inputs for Python API and Python/C++ exchange tests."""

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene, T4Frame
from t4scene.data.ego import EgoStatus
from t4scene.data.objects import Annotations, BoxAnnotations, PolygonAnnotations
from t4scene.data.traffic_light import TrafficLights


@pytest.fixture
def packed_scene():
    frames = []
    for i in range(5):
        polygon = PolygonAnnotations(
            positions=np.array([[i, 0.0, 0.0]]),
            track_ids=("polygon",),
            vertices=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) + i,
            offsets=np.array([0, 3]),
            footprint_available=np.array([True]),
        )
        annotations = (
            None
            if i == 2
            else Annotations(
                boxes=BoxAnnotations(
                    np.zeros((i + 1, 3)), track_ids=tuple(str(j) for j in range(i + 1))
                ),
                polygons=polygon,
                timestamp_ns=i * 10,
            )
        )
        signals = (
            None
            if i == 2
            else TrafficLights(
                group_ids=np.array([100 + i]),
                element_offsets=np.array([0, 2]),
                element_colors=np.array([1, 2]),
                timestamp_ns=i * 10,
            )
        )
        frames.append(
            T4Frame(
                i + 20,
                i * 10,
                annotations=annotations,
                traffic_lights=signals,
                ego_status=EgoStatus(ego_pose_3d=np.eye(4)),
                goal_pose_3d=np.eye(4),
            )
        )
    return T4Scene.from_frames(SceneMetadata("slice"), frames[:4], frames[4:])


@pytest.fixture
def native_road():
    lanelet2 = pytest.importorskip("lanelet2")
    core = lanelet2.core

    def point(identity, x, y):
        return core.Point3d(identity, x, y, 3)

    left = core.LineString3d(10, [point(1, 100, 102), point(2, 120, 102)])
    right = core.LineString3d(11, [point(3, 100, 98), point(4, 120, 98)])
    lane = core.Lanelet(20, left, right, core.AttributeMap({"subtype": "road"}))
    center = core.LineString3d(12, [point(5, 100, 100), point(6, 120, 100.5)])
    lane.centerline = center
    stop = core.LineString3d(13, [point(7, 109, 98), point(8, 109, 102)])
    bulb = core.LineString3d(14, [point(9, 150, 103), point(15, 150, 104)])
    light = core.TrafficLight(30, core.AttributeMap(), [bulb], stop)
    lane.addRegulatoryElement(light)
    native = core.LaneletMap()
    native.add(lane)
    native.add(point(40, 108, 100))
    return native
