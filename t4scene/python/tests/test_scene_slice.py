"""Time slicing preserves packed observations without materializing Frames."""

import numpy as np
import pytest

from t4scene.data.ego import EgoSequence
from t4scene.data.frame import T4Frame
from t4scene.data.objects import Objects, PolygonObjects
from t4scene.data.scene import SceneMetadata, T4Scene


def test_derived_scene_can_be_published_with_its_own_id():
    scene = T4Scene(SceneMetadata("original"), np.array([0, 1]), 0)
    sliced = scene.slice_time(0, 1)
    local = scene.reanchor((1.0, 2.0, 0.0))
    assert sliced.scene_metadata.scene_id == local.scene_metadata.scene_id == "original"
    sliced.scene_metadata.scene_id = "window"
    local.scene_metadata.scene_id = "local"
    assert scene.to_proto().scene_metadata.scene_id == "original"
    assert sliced.to_proto().scene_metadata.scene_id == "window"


def test_slice_rebases_both_packing_levels_and_preserves_views(monkeypatch, packed_scene):
    original = packed_scene
    expected = [original.frame_at(i) for i in range(1, 4)]

    def no_frames(*args):
        raise AssertionError("slicing must stay columnar")

    monkeypatch.setattr(T4Scene, "frame_at", no_frames)
    sliced = original.slice_time(1, 4)
    monkeypatch.undo()
    sliced.validate()
    assert sliced.current_index == 2
    np.testing.assert_array_equal(sliced.frame_indices, [21, 22, 23])
    np.testing.assert_array_equal(sliced.object_annotations.box_offsets, [0, 2, 2, 6])
    np.testing.assert_array_equal(sliced.object_annotations.polygon_offsets, [0, 1, 1, 2])
    np.testing.assert_array_equal(sliced.object_annotations.values.polygons.offsets, [0, 3, 6])
    np.testing.assert_array_equal(sliced.traffic_lights.group_offsets, [0, 1, 1, 2])
    np.testing.assert_array_equal(sliced.traffic_lights.values.element_offsets, [0, 2, 4])
    for i, before in enumerate(expected):
        after = sliced.frame_at(i)
        assert after.timestamp_ns == before.timestamp_ns
        if before.annotations is None:
            assert after.annotations is None
            assert after.traffic_lights is None
        else:
            np.testing.assert_array_equal(
                after.annotations.polygons.vertices, before.annotations.polygons.vertices
            )
            assert after.annotations.boxes.track_ids == before.annotations.boxes.track_ids
            np.testing.assert_array_equal(
                after.traffic_lights.element_colors, before.traffic_lights.element_colors
            )
    assert np.shares_memory(sliced.ego.poses_3d, original.ego.poses_3d)
    assert np.shares_memory(
        sliced.object_annotations.values.polygons.vertices,
        original.object_annotations.values.polygons.vertices,
    )
    np.testing.assert_array_equal(
        original.object_annotations.values.polygons.offsets, [0, 3, 6, 9, 12]
    )


@pytest.mark.parametrize("bounds", [(-1, 4), (0, 3), (4, 5), (0, 6), (3, 3)])
def test_slice_rejects_bounds_excluding_anchor(bounds, packed_scene):
    with pytest.raises(ValueError):
        packed_scene.slice_time(*bounds)


def test_slice_retains_anchor_payload_and_map_and_does_not_validate_future(packed_scene):
    scene = packed_scene
    marker = {"format": "slice-test"}
    scene.model_data = marker
    scene.goal_poses_3d[-1] = np.nan
    result = scene.slice_time(3, 4, slice_model_data=lambda data, start, stop: data)
    result.validate()
    assert result.model_data is marker
    assert result.map is scene.map
    assert result.current_index == 0


@pytest.mark.parametrize(
    "case", ["valid", "missing", "partial", "nan", "reflection", "scaled", "unavailable"]
)
def test_vectorized_ego_validation_preserves_row_semantics(case):
    poses = np.ma.array(np.tile(np.eye(4), (3, 1, 1)), mask=False)
    available = np.ones(3, dtype=bool)
    if case == "missing":
        poses.mask[1] = True
    if case == "partial":
        poses.mask[1, 0, 0] = True
    if case == "nan":
        poses[1, 0, 0] = np.nan
    if case == "reflection":
        poses[1, 0, 0] = -1
    if case == "scaled":
        poses[1, 0, 0] = 2
    if case == "unavailable":
        poses[1] = np.nan
        available[1] = False
    ego = EgoSequence(poses_3d=poses, available=available)

    def row_check():
        for i in range(3):
            state = ego.at(i)
            if state is not None:
                state.validate()

    if case in {"partial", "nan", "reflection", "scaled"}:
        with pytest.raises(ValueError):
            row_check()
        with pytest.raises(ValueError):
            ego.validate(3)
    else:
        row_check()
        ego.validate(3)


@pytest.mark.parametrize("bounds", [(1, 4), (0, 5)])
def test_payload_requires_explicit_policy_even_for_full_range(bounds, packed_scene):
    scene = packed_scene
    scene.model_data = {"rows": np.arange(5)}
    with pytest.raises(ValueError, match="slice_model_data"):
        scene.slice_time(*bounds)


def test_payload_callback_receives_original_bounds_and_rebases_rows(packed_scene):
    scene = packed_scene
    original = {"rows": np.arange(5)}
    scene.model_data = original
    calls = []

    def cut(data, start, stop):
        assert data is original
        calls.append((start, stop))
        return {"rows": data["rows"][start:stop]}

    result = scene.slice_time(1, 4, slice_model_data=cut)
    assert calls == [(1, 4)]
    np.testing.assert_array_equal(result.model_data["rows"], [1, 2, 3])
    np.testing.assert_array_equal(scene.model_data["rows"], np.arange(5))
    assert scene.slice_time(1, 4, slice_model_data=lambda *args: None).model_data is None


@pytest.mark.parametrize("payload", [None, {}])
def test_empty_payload_needs_no_callback(payload, packed_scene):
    scene = packed_scene
    scene.model_data = payload
    assert scene.slice_time(1, 4).model_data is payload


def test_packing_unavailable_polygon_footprints_retains_empty_geometry():
    polygon = PolygonObjects(
        positions=np.zeros((1, 3)),
        track_ids=("object",),
        vertices=np.empty((0, 2)),
        offsets=np.array([0, 0]),
        footprint_available=np.array([False]),
    )
    frames = [T4Frame(i, i * 100_000_000, annotations=Objects(polygons=polygon)) for i in range(2)]
    scene = T4Scene.from_frames(SceneMetadata("empty-footprints"), frames)
    scene.validate()
    packed = scene.object_annotations.values.polygons
    assert packed.vertices.shape == (0, 2)
    np.testing.assert_array_equal(packed.offsets, [0, 0, 0])
    np.testing.assert_array_equal(packed.footprint_available, [False, False])
    assert packed.track_ids == ("object", "object")


def test_window_owns_its_write_protection(packed_scene):
    parent = np.ma.array(np.repeat(np.eye(4)[None], 5, axis=0), mask=False)
    packed_scene.goal_poses_3d = parent
    view = packed_scene.slice_time(2, 4).goal_poses_3d
    with pytest.raises(ValueError):
        view[0, 0, 3] = 10
    with pytest.raises(ValueError):
        view.mask[0, 0, 3] = True
    parent[2, 0, 3] = 2
    assert view[0, 0, 3] == 2


def test_validate_edited_index_and_interval(packed_scene):
    packed_scene.current_index = len(packed_scene.timestamps_ns)
    with pytest.raises(ValueError, match="current_index"):
        packed_scene.validate()
    scene = T4Scene(SceneMetadata("extreme"), np.array([-(2**63), 0]), 0)
    with pytest.raises(ValueError, match="interval"):
        scene.validate()


def test_validate_sensor_shapes_after_edits():
    from t4scene.data.camera import Camera, Cameras
    from t4scene.data.lidar import Lidar

    camera = Camera("front")
    cloud = Lidar()
    scene = T4Scene(
        SceneMetadata("sensor"),
        np.array([0]),
        0,
        cameras=[Cameras({"front": camera})],
        lidar=[cloud],
    )
    camera.image = np.zeros((2, 3))
    with pytest.raises(ValueError, match="camera image"):
        scene.validate()
    camera.image = None
    cloud.lidar_pc = np.zeros((2, 4))
    with pytest.raises(ValueError, match="LiDAR points"):
        scene.validate()
