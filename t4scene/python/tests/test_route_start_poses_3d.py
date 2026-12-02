import numpy as np
import pytest

from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import planar_pose
from t4scene.requirements import SceneRequirements


def _start():
    start = np.eye(4)
    start[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    start[:3, 3] = [1.0, 2.0, 0.5]
    return start


def test_route_start_transforms_keep_missing_rows():
    poses = np.ma.array(np.stack((_start(), np.eye(4))), mask=False)
    poses[1] = np.ma.masked
    scene = T4Scene(SceneMetadata("starts"), np.array([0, 10]), 0, route_start_poses_3d=poses)
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(restored.route_start_poses_3d.mask, poses.mask)
    np.testing.assert_array_equal(restored.route_start_pose_3d, _start())
    np.testing.assert_allclose(planar_pose(restored.route_start_pose_3d), [1.0, 2.0, np.pi / 2])
    assert restored.frame_at(1).route_start_pose_3d is None


def test_route_start_follows_frames_slices_and_a_new_anchor():
    later = _start()
    later[:3, 3] = [7.0, 8.0, 0.0]
    scene = T4Scene.from_frames(
        SceneMetadata("starts"),
        [T4Frame(0, 10, route_start_pose_3d=_start())],
        [T4Frame(1, 20), T4Frame(2, 30, route_start_pose_3d=later)],
    )
    assert scene.frame_at(1).route_start_pose_3d is None
    np.testing.assert_array_equal(scene.frame_at(2).route_start_pose_3d, later)

    cut = scene.slice_time(0, 2)
    assert cut.route_start_poses_3d.shape == (2, 4, 4)
    np.testing.assert_array_equal(cut.route_start_pose_3d, _start())

    # A new anchor at (1, 2) turned a quarter left: the start is at its origin, facing ahead.
    moved = scene.reanchor((1.0, 2.0, np.pi / 2))
    np.testing.assert_allclose(planar_pose(moved.route_start_pose_3d), [0.0, 0.0, 0.0], atol=1e-12)
    assert moved.route_start_pose_3d[2, 3] == 0.5  # height is kept
    assert np.ma.getmaskarray(moved.route_start_poses_3d)[1].all()


@pytest.mark.parametrize(
    "pose",
    [
        np.diag([np.nan, 1.0, 1.0, 1.0]),
        np.diag([0.5, 1.0, 1.0, 1.0]),
        np.diag([1.0, 1.0, 1.0, 0.0]),
        np.ma.array(np.eye(4), mask=np.eye(4, dtype=bool)),
    ],
)
def test_invalid_route_start_transforms_are_rejected_by_checked_codecs(pose):
    scene = T4Scene(SceneMetadata("invalid"), np.array([0]), 0, route_start_poses_3d=pose[None])
    with pytest.raises(ValueError, match="route_start_poses_3d"):
        scene.validate()
    with pytest.raises(ValueError, match="route_start_poses_3d"):
        scene.to_proto()
    with pytest.raises(ValueError, match="route_start_poses_3d"):
        T4Scene.from_proto(scene.to_proto(validate=False))


def test_route_start_is_a_scene_requirement():
    scene = T4Scene(SceneMetadata("start"), np.array([10]), current_index=0)
    req = SceneRequirements(fields={"route_start"})
    with pytest.raises(ValueError, match="missing Scene field: route_start"):
        req.validate(scene)
    scene.route_start_poses_3d = np.ma.masked_all((1, 4, 4))
    req.validate(scene)
