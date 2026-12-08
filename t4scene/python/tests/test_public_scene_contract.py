"""Public data can represent partial sources without allocating model-shaped tensors."""

import numpy as np
import pytest

from t4scene.data.ego import EgoSequence, EgoShape, EgoStatus
from t4scene.data.frame import T4Frame
from t4scene.data.lidar import Lidar
from t4scene.data.map import MapReference
from t4scene.data.objects import Objects, BoxObjects, ObjectCategory
from t4scene.data.scene import SceneMetadata, T4Scene
from t4scene.data.traffic_light import TrafficLights


def test_scene_serialization_preserves_unknown_dimensions_and_category():
    positions = np.ma.array([[1.0, 2.0, 0.0]], mask=[[False, False, True]])
    dimensions = np.ma.array([[2.0, 4.0, 0.0]], mask=[[False, False, True]])
    labels = np.ma.array([ObjectCategory.VEHICLE], dtype=np.int32)
    objects = Objects(boxes=BoxObjects(positions, dimensions=dimensions, labels=labels))
    scene = T4Scene.from_frames(SceneMetadata("sample"), [T4Frame(0, 10, annotations=objects)])
    scene.validate()
    restored = T4Scene.from_proto(scene.to_proto())
    assert restored.current_frame.annotations.boxes.positions.mask[0, 2]
    assert restored.current_frame.annotations.boxes.dimensions.mask[0, 2]
    assert restored.current_frame.annotations.boxes.labels[0] == ObjectCategory.VEHICLE
    assert restored.current_frame.annotations.boxes.track_ids is None


def test_construction_shares_arrays_and_static_map_across_frames():
    map_data = MapReference(
        "a" * 64, scope="full", has_elevation=True, global_origin=np.array([0, 0, 0])
    )
    frames = [T4Frame(i, i * 100000, map=map_data) for i in range(3)]
    scene = T4Scene.from_frames(SceneMetadata("sample"), frames)
    scene.validate()
    assert frames[0].map is frames[2].map
    assert frames[0].map is map_data
    assert not hasattr(frames[0], "__dict__")


def test_signal_only_future_requires_no_ego_or_objects():
    signals = TrafficLights(
        group_ids=np.array([101]), element_offsets=np.array([0, 1]), element_colors=np.array([1])
    )
    future = T4Frame(1, 200, traffic_lights=signals)
    scene = T4Scene.from_frames(SceneMetadata("signals"), [T4Frame(0, 100)], [future])
    scene.validate()
    assert future.ego_status is None
    assert future.annotations is None
    scene.timestamps_ns[1] = 100
    with pytest.raises(ValueError, match="increase strictly"):
        scene.validate()


@pytest.mark.parametrize(
    ("timestamps_ns", "message"),
    [
        (np.array([10, 20, 31]), "equally spaced"),
        (np.ma.array([10, 20, 30], mask=[False, True, False]), "known integers"),
    ],
)
def test_scene_rejects_irregular_or_masked_reference_times(timestamps_ns, message):
    scene = T4Scene(SceneMetadata("invalid-grid"), timestamps_ns, current_index=1)
    with pytest.raises(ValueError, match=message):
        scene.validate()


def test_frame_indices_must_be_integers_and_fit_in_wire_type():
    metadata = SceneMetadata("indices")
    timestamps = np.array([10])
    scene = T4Scene(metadata, timestamps, 0, frame_indices=np.array([1.75]))
    with pytest.raises(ValueError, match="known integers"):
        scene.validate()

    scene.frame_indices = np.array([2**63], dtype=np.uint64)
    with pytest.raises(ValueError, match="fit in int64"):
        scene.validate()
    with pytest.raises(ValueError, match="outside int64"):
        scene.to_proto(validate=False)

    scene.frame_indices[0] -= np.uint64(1)
    assert T4Scene.from_proto(scene.to_proto()).current_frame.frame_index == 2**63 - 1


def test_missing_empty_and_masked_categories_differ():
    Objects(boxes=BoxObjects(np.empty((0, 3)), labels=np.empty(0, dtype=np.int32))).validate()
    labels = np.ma.array([0, 999], mask=[False, True], dtype=np.int32)
    objects = Objects(boxes=BoxObjects(np.zeros((2, 3)), labels=labels))
    frame = T4Frame(0, 10, annotations=objects)
    frame.validate()
    labels.mask[1] = False
    with pytest.raises(ValueError, match="unknown public category"):
        objects.validate()
    with pytest.raises(ValueError, match="unknown public category"):
        frame.validate()
    with pytest.raises(ValueError, match="shape"):
        Objects(boxes=BoxObjects(np.zeros((2, 3)), velocities=np.ones((1, 2)))).validate()


def test_vocabulary_has_stable_ids_and_geometry_does_not_invent_offsets():
    assert ObjectCategory.CAR == 2
    assert ObjectCategory.PEDESTRIAN == 7
    assert len(ObjectCategory.__members__) == len({category.value for category in ObjectCategory})
    shape = EgoShape(length=4.5, width=1.8)
    assert shape.wheel_base is None
    assert shape.rear_axle_to_center is None
    EgoStatus(ego_shape=shape).validate()


def test_scene_angular_velocity_is_stored_independently_of_pose():
    pose = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    known = EgoStatus(angular_velocity_3d=np.array([1.0, -3.0, 2.0]), ego_pose_3d=pose)
    np.testing.assert_allclose(known.angular_velocity, [1, 2, 3])
    assert known.yaw_rate == 3
    unknown_pose = EgoStatus(angular_velocity_3d=np.array([1.0, -3.0, 2.0]))
    np.testing.assert_allclose(unknown_pose.angular_velocity_3d, [1, -3, 2])
    assert unknown_pose.yaw_rate is None
    sequence = EgoSequence.from_statuses([known, unknown_pose])
    np.testing.assert_allclose(sequence.angular_velocities_3d, [[1, -3, 2], [1, -3, 2]])
    assert sequence.at(1).yaw_rate is None


@pytest.mark.parametrize("scope", ["full", "local"])
def test_map_scope_accepts_full_or_local(scope):
    map_data = MapReference("a" * 64, has_elevation=True, scope=scope)
    map_data.validate()
    map_data.scope = "partial"
    with pytest.raises(ValueError, match="scope"):
        map_data.validate()


@pytest.mark.parametrize("masked", [False, True])
def test_lidar_normalization_preserves_missing_components(masked):
    points = np.arange(20, dtype=np.float64).reshape(2, 10)[:, ::2]
    if masked:
        points = np.ma.array(points, mask=False)
        points.mask[0, 1] = True
    lidar = Lidar(points)
    assert lidar.lidar_pc.dtype == np.float32
    assert lidar.lidar_pc.flags.c_contiguous
    assert np.ma.isMaskedArray(lidar.lidar_pc) == masked
    np.testing.assert_array_equal(
        lidar.lidar_pc.data if masked else lidar.lidar_pc, points.data if masked else points
    )
    np.testing.assert_array_equal(np.ma.getmaskarray(lidar.lidar_pc), np.ma.getmaskarray(points))
    assert lidar.lidar_pc[0, 0] == 0  # Observed zero is retained as valid.


@pytest.mark.parametrize("field", ["timestamp_ns", "frame_index"])
@pytest.mark.parametrize(
    "value", [1.9, True, np.bool_(False), np.timedelta64(1, "ns"), np.uint64(2**63)]
)
def test_frame_packing_rejects_invalid_integer_fields(field, value):
    frame = T4Frame(1, 100)
    setattr(frame, field, value)
    with pytest.raises(ValueError, match=field):
        frame.validate()
    with pytest.raises(ValueError, match=field):
        T4Scene.from_frames(SceneMetadata("bad-frame"), [frame])


def test_numpy_unsigned_anchor_supports_window_operations():
    scene = T4Scene(SceneMetadata("anchor"), np.arange(3), np.uint64(1))
    assert [frame.timestamp_ns for frame in scene.frames] == [0, 1]
    assert [frame.timestamp_ns for frame in scene.future_frames] == [2]
    assert scene.slice_time(1, 3).current_index == 0


def test_scene_rejects_duration_as_current_index():
    metadata = SceneMetadata("anchor")
    timestamps = np.arange(3, dtype=np.int64)
    duration = np.timedelta64(1, "ns")
    with pytest.raises(ValueError, match="current_index"):
        T4Scene(metadata, timestamps, duration)

    scene = T4Scene(metadata, timestamps, 1)
    scene.current_index = duration
    with pytest.raises(ValueError, match="current_index"):
        scene.validate()
