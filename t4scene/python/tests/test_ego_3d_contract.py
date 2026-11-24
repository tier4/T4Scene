"""Canonical Scene vectors, projection dependencies and timing under vehicle tilt."""

import numpy as np
import pytest

Rotation = pytest.importorskip("scipy.spatial.transform").Rotation

from t4scene.data.ego import EgoSequence, EgoStatus


def test_tilted_motion_projects_without_losing_vertical_components():
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [0.3, -0.4, 1.2]).as_matrix()
    pose[:3, 3] = [12, 4, 2]
    velocity, acceleration = np.array([-5.0, 0.2, 0.6]), np.array([1.0, -0.3, 0.8])
    state = EgoStatus(
        ego_pose_3d=pose,
        ego_velocity_3d=pose[:3, :3] @ velocity,
        ego_acceleration_3d=pose[:3, :3] @ acceleration,
        angular_velocity_3d=pose[:3, :3] @ [0.1, -0.2, 0.3],
        odometry_timestamp_ns=100,
        acceleration_timestamp_ns=100,
    )
    state.validate()
    assert state.longitudinal_speed == pytest.approx(-5)
    assert state.longitudinal_acceleration == pytest.approx(1)
    assert state.yaw_rate == pytest.approx(0.3)
    np.testing.assert_allclose(state.ego_velocity, state.ego_velocity_3d[:2])
    state.ego_velocity_3d *= 2
    assert state.longitudinal_speed == pytest.approx(-10)
    with pytest.raises(AttributeError):
        state.ego_velocity = np.zeros(2)
    sequence = EgoSequence.from_statuses([state, None])
    sequence.validate(2)
    assert sequence.at(0).longitudinal_speed == pytest.approx(-10)
    assert sequence.at(1) is None
    assert sequence.longitudinal_speeds.mask[1]


def test_missing_vertical_component_is_not_zero_and_only_masks_dependent_projection():
    planar = EgoStatus.from_planar(
        ego_pose=np.array([0.0, 0.0, 0.0]), ego_velocity=np.array([3.0, 1.0])
    )
    assert planar.ego_velocity_3d.mask.tolist() == [False, False, True]
    assert planar.ego_pose_3d.mask[2, 3]
    assert planar.longitudinal_speed == 3
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 0.4).as_matrix()
    planar.ego_pose_3d = pose
    assert planar.longitudinal_speed is None
    np.testing.assert_allclose(planar.ego_velocity, [3, 1])


def test_acceleration_projection_requires_matching_pose_time():
    state = EgoStatus(
        ego_pose_3d=np.eye(4),
        ego_acceleration_3d=np.array([2.0, 0.0, 0.0]),
        odometry_timestamp_ns=100,
        acceleration_timestamp_ns=90,
    )
    assert state.longitudinal_acceleration is None
    assert EgoSequence.from_statuses([state]).longitudinal_accelerations.mask[0]
    state.acceleration_timestamp_ns = 100
    assert state.longitudinal_acceleration == 2


@pytest.mark.parametrize("clock", ["odometry_timestamp_ns", "acceleration_timestamp_ns"])
def test_masked_scalar_reference_time_keeps_acceleration_unknown(clock):
    state = EgoStatus(
        ego_pose_3d=np.eye(4),
        ego_acceleration_3d=np.array([2.0, 0.0, 0.0]),
        odometry_timestamp_ns=100,
        acceleration_timestamp_ns=100,
    )
    setattr(state, clock, np.ma.array(100, dtype=np.int64, mask=True))
    state.validate()
    assert state.longitudinal_acceleration is None
    assert EgoSequence.from_statuses([state]).at(0).longitudinal_acceleration is None


def test_protobuf_preserves_scene_vectors():
    pytest.importorskip("google.protobuf")
    from t4scene.data.scene import SceneMetadata, T4Scene
    from t4scene.protobuf import from_proto, to_proto

    state = EgoStatus.from_planar(ego_pose=np.zeros(3), ego_velocity=np.array([4.0, 2.0]))
    scene = T4Scene(SceneMetadata("3d"), np.array([100]), 0, ego=EgoSequence.from_statuses([state]))
    wire = to_proto(scene)
    assert wire.ego.HasField("velocities_3d")
    restored = from_proto(wire)
    assert restored.ego.velocities_3d.mask[0, 2]
    assert restored.current_frame.ego_status.longitudinal_speed == 4


def test_planar_vector_lifting_requires_xy_for_velocity_and_acceleration():
    for field in ("velocities", "accelerations"):
        with pytest.raises(ValueError, match="two components"):
            EgoSequence.from_planar(**{field: np.array([[5.0]])})


@pytest.mark.parametrize("width", [2, 4])
def test_planar_pose_requires_xy_and_yaw(width):
    with pytest.raises(ValueError, match="three components"):
        EgoSequence.from_planar(poses=np.zeros((1, width)))


@pytest.mark.parametrize("dtype", [np.float16, np.int8])
def test_planar_pose_lifts_low_precision_radians_to_a_rigid_rotation(dtype):
    pose = np.array([0, 0, 1], dtype=dtype)
    state = EgoStatus.from_planar(pose)
    state.validate()
    expected = Rotation.from_euler("z", 1.0).as_matrix()
    np.testing.assert_allclose(state.ego_pose_3d[:3, :3], expected, atol=1e-15)
