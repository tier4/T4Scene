import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import planar_pose


def test_goal_transforms_keep_flat_and_missing_rows():
    goal = np.array([[0.0, -1.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0], [0, 0, 1, 0], [0, 0, 0, 1]])
    poses = np.ma.array(np.stack((goal, np.eye(4))), mask=False)
    poses[1] = np.ma.masked
    scene = T4Scene(SceneMetadata("goals"), np.array([0, 10]), 0, goal_poses_3d=poses)
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(restored.goal_poses_3d.mask, poses.mask)
    np.testing.assert_array_equal(restored.goal_pose_3d, goal)
    np.testing.assert_allclose(planar_pose(restored.goal_pose_3d), [1.0, 2.0, np.pi / 2])
    assert restored.frame_at(1).goal_pose_3d is None


@pytest.mark.parametrize(
    "pose",
    [
        np.diag([np.nan, 1.0, 1.0, 1.0]),
        np.diag([0.5, 1.0, 1.0, 1.0]),
        np.diag([1.0, 1.0, 1.0, 0.0]),
        np.ma.array(np.eye(4), mask=np.eye(4, dtype=bool)),
    ],
)
def test_invalid_goal_transforms_are_rejected_by_checked_codecs(pose):
    scene = T4Scene(SceneMetadata("invalid-goal"), np.array([0]), 0, goal_poses_3d=pose[None])
    with pytest.raises(ValueError, match="goal_poses_3d"):
        scene.validate()
    with pytest.raises(ValueError, match="goal_poses_3d"):
        scene.to_proto()
    with pytest.raises(ValueError, match="goal_poses_3d"):
        T4Scene.from_proto(scene.to_proto(validate=False))
