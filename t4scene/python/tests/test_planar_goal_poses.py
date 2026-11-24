import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene


def test_planar_goals_keep_partial_and_missing_rows():
    poses = np.ma.array(
        [[1, 2, 0.6, 0.8], [np.nan, 2, 0.5, np.nan], [np.nan] * 4],
        mask=[[False] * 4, [True, False, False, True], [True] * 4],
    )
    scene = T4Scene(SceneMetadata("goals"), np.array([0, 10, 20]), 1, goal_poses=poses)
    scene.validate()
    restored = T4Scene.from_proto(scene.to_proto())
    np.testing.assert_array_equal(restored.goal_poses.mask, poses.mask)
    np.testing.assert_array_equal(restored.goal_poses.compressed(), poses.compressed())
    assert restored.frame_at(2).goal_pose is None


@pytest.mark.parametrize(
    "pose",
    [
        [np.nan, 0, 1, 0],
        [0, 0, 0, 0],
        [0, 0, 0.7, 0.8],
        np.ma.array([0, 0, np.inf, 0], mask=[False, False, False, True]),
    ],
)
def test_invalid_planar_goals_are_rejected_by_checked_codecs(pose):
    scene = T4Scene(
        SceneMetadata("invalid-goal"), np.array([0]), 0, goal_poses=np.asanyarray(pose)[None, :]
    )
    with pytest.raises(ValueError, match="goal_poses"):
        scene.validate()
    with pytest.raises(ValueError, match="goal_poses"):
        scene.to_proto()
    with pytest.raises(ValueError, match="goal_poses"):
        T4Scene.from_proto(scene.to_proto(validate=False))
