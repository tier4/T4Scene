# Extracted from tier4/e2e-devkit eff9d2391332f3e96c8d3c42293e5e19a8cf9298.
"""Columnar contracts preserve missing data and expose shared single-frame views."""

import numpy as np
import pytest

from t4scene.data.ego import EgoSequence, EgoStatus, planar_pose_3d
from t4scene.data.frame import T4Frame
from t4scene.data.map import MapReference
from t4scene.data.objects import Annotations, AnnotationSequence, BoxAnnotations
from t4scene.data.scene import SceneMetadata, T4Scene
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence


def test_scene_views_share_columns_and_static_map():
    poses = np.arange(9, dtype=float).reshape(3, 3)
    map_data = MapReference("a" * 64, scope="full", has_elevation=True)
    scene = T4Scene(
        SceneMetadata("case"),
        np.array([10, 20, 30]),
        1,
        ego=EgoSequence.from_planar(poses=poses),
        map=map_data,
    )
    scene.validate()
    frame = scene.frame_at(0)
    assert np.shares_memory(frame.ego_status.ego_pose_3d, scene.ego.poses_3d)
    assert frame.map is map_data
    assert scene.current_frame.map is map_data
    assert scene.frame_at(2).map is map_data
    assert len(scene.frames) == 2
    assert len(scene.future_frames) == 1
    assert "frames" not in T4Scene.__dataclass_fields__


@pytest.mark.parametrize("with_map", [False, True])
def test_pack_shares_one_map_across_history_current_and_future(with_map):
    map_data = MapReference("a" * 64, scope="full", has_elevation=True) if with_map else None
    scene = T4Scene.from_frames(
        SceneMetadata("case"),
        [T4Frame(0, 10, map=map_data), T4Frame(1, 20, map=map_data)],
        [T4Frame(2, 30, map=map_data)],
    )
    scene.validate()
    assert scene.map is map_data
    assert all(scene.frame_at(i).map is map_data for i in range(3))


@pytest.mark.parametrize("different_index", [0, 1, 2])
@pytest.mark.parametrize("missing", [False, True])
def test_pack_rejects_distinct_or_missing_maps(different_index, missing):
    map_data = MapReference("a" * 64, scope="full", has_elevation=True)
    frames = [T4Frame(i, (i + 1) * 10, map=map_data) for i in range(3)]
    frames[different_index].map = (
        None if missing else MapReference("a" * 64, scope="full", has_elevation=True)
    )
    with pytest.raises(ValueError, match="same map instance"):
        T4Scene.from_frames(SceneMetadata("case"), frames[:2], frames[2:])


def test_scene_validates_static_map():
    scene = T4Scene(
        SceneMetadata("case"),
        np.array([10]),
        0,
        map=MapReference("a" * 64, has_elevation=True, scope="invalid"),
    )
    with pytest.raises(ValueError, match="scope"):
        scene.validate()


def test_ragged_objects_preserve_empty_missing_and_partial_columns():
    first = Annotations(boxes=BoxAnnotations(np.array([[1.0, 2.0, 3.0]]), labels=np.array([2])))
    empty = Annotations(boxes=BoxAnnotations(np.empty((0, 3))))
    last = Annotations(boxes=BoxAnnotations(np.array([[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])))
    packed = AnnotationSequence.from_frames([first, empty, None, last])
    packed.validate(4)
    np.testing.assert_array_equal(packed.box_offsets, [0, 1, 1, 1, 3])
    assert packed.at(1).boxes.positions.shape == (0, 3)
    assert packed.at(2) is None
    assert np.ma.getmaskarray(packed.at(3).boxes.labels).all()
    assert np.shares_memory(packed.at(3).boxes.positions, packed.values.boxes.positions)


def test_pack_preserves_missing_ego_and_sensor_references():
    origin = np.array([0.0, 0.0, 1.0, 0.0])
    frames = [
        T4Frame(3, 10, global_origin=origin),
        T4Frame(
            4, 20, global_origin=origin, ego_status=EgoStatus.from_planar(ego_pose=np.zeros(3))
        ),
    ]
    scene = T4Scene.from_frames(SceneMetadata("case"), frames)
    scene.validate()
    assert scene.frame_at(0).ego_status is None
    assert scene.current_frame.ego_status.ego_velocity is None
    assert scene.frame_at(0).global_origin is origin
    frames[0].global_origin = np.array([100000.0, 200000.0, 1.0, 0.0])
    frames[1].global_origin = np.array([100001.0, 200001.0, 1.0, 0.0])
    with pytest.raises(ValueError, match="shared coordinates"):
        T4Scene.from_frames(SceneMetadata("case"), frames)


def test_time_varying_goals_survive_frame_roundtrip():
    first_goal = np.array([1.0, 2.0, 1.0, 0.0])
    future_goal = np.array([3.0, 4.0, 0.0, 1.0])
    future_goal_3d = np.eye(4)
    future_goal_3d[:3, 3] = [3.0, 4.0, 5.0]
    scene = T4Scene.from_frames(
        SceneMetadata("route-update"),
        [T4Frame(0, 10, goal_pose=first_goal)],
        [T4Frame(1, 20), T4Frame(2, 30, goal_pose=future_goal, goal_pose_3d=future_goal_3d)],
    )
    scene.validate()
    np.testing.assert_array_equal(scene.goal_pose, first_goal)
    assert scene.goal_pose_3d is None
    assert scene.frame_at(1).goal_pose is None
    np.testing.assert_array_equal(scene.frame_at(2).goal_pose, future_goal)
    np.testing.assert_array_equal(scene.frame_at(2).goal_pose_3d, future_goal_3d)
    assert np.shares_memory(scene.frame_at(2).goal_pose, scene.goal_poses)


@pytest.mark.parametrize(
    ("owner", "field"),
    [
        ("scene", "timestamps_ns"),
        ("scene", "frame_indices"),
        ("ego", "available"),
        ("annotations", "box_offsets"),
        ("annotations", "available"),
        ("traffic_lights", "group_offsets"),
        ("traffic_lights", "available"),
    ],
)
def test_validation_rejects_missing_structural_values(owner, field):
    scene = T4Scene(
        SceneMetadata("case"),
        np.array([10, 20]),
        1,
        frame_indices=np.array([0, 1]),
        ego=EgoSequence(available=np.array([True, True])),
        annotations=AnnotationSequence.from_frames(
            [Annotations(boxes=BoxAnnotations(np.zeros((1, 3))))] * 2
        ),
        traffic_lights=TrafficLightSequence.from_frames(
            [
                TrafficLights(
                    group_ids=np.array([30]),
                    element_offsets=np.array([0, 1]),
                    element_colors=np.array([1]),
                )
            ]
            * 2
        ),
    )
    target = scene if owner == "scene" else getattr(scene, owner)
    values = np.ma.array(getattr(target, field), mask=False)
    setattr(target, field, values)
    scene.validate()  # MaskedArray is allowed when every structural value is known.
    assert scene.current_frame.timestamp_ns == 20

    values.mask[1] = True
    with pytest.raises(ValueError):
        scene.validate()
