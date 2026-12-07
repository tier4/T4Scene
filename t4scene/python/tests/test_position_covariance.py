import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoStatus

# Position known to 0.3 m along x and 0.2 m along y, with x and y correlated.
COVARIANCE = np.array([[0.09, 0.02, 0.0], [0.02, 0.04, 0.0], [0.0, 0.0, 0.25]])


def _scene(covariances):
    ego = EgoSequence(position_covariances_3d=covariances, available=np.ones(2, bool))
    return T4Scene(SceneMetadata("covariance"), np.array([0, 10]), 0, ego=ego)


def test_position_covariance_keeps_missing_rows():
    covariances = np.ma.array(np.stack((COVARIANCE, np.eye(3))), mask=False)
    covariances[1] = np.ma.masked
    restored = T4Scene.from_proto(_scene(covariances).to_proto())
    np.testing.assert_array_equal(
        np.ma.getmaskarray(restored.ego.position_covariances_3d), covariances.mask
    )
    np.testing.assert_array_equal(restored.ego.at(0).position_covariance_3d, COVARIANCE)
    assert restored.ego.at(1).position_covariance_3d is None
    assert restored.slice_time(0, 1).ego.position_covariances_3d.shape == (1, 3, 3)


def test_position_covariance_survives_a_status_round_trip():
    statuses = [EgoStatus(position_covariance_3d=COVARIANCE), None, EgoStatus()]
    sequence = EgoSequence.from_statuses(statuses)
    assert sequence.position_covariances_3d.shape == (3, 3, 3)
    np.testing.assert_array_equal(sequence.at(0).position_covariance_3d, COVARIANCE)
    assert sequence.at(2).position_covariance_3d is None


def test_position_covariance_rotates_with_the_frame():
    scene = _scene(np.stack((COVARIANCE, COVARIANCE)))
    yaw = 0.7
    moved = scene.reanchor((3.0, -4.0, yaw)).ego.position_covariances_3d
    c, s = np.cos(yaw), np.sin(yaw)
    to_new = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(moved[0], to_new @ COVARIANCE @ to_new.T, atol=1e-15)
    # A quarter turn swaps the x and y variances and flips the sign of their correlation.
    quarter = scene.reanchor((0.0, 0.0, np.pi / 2)).ego.position_covariances_3d[0]
    np.testing.assert_allclose(
        quarter, [[0.04, -0.02, 0.0], [-0.02, 0.09, 0.0], [0.0, 0.0, 0.25]], atol=1e-15
    )
    # The uncertainty itself does not depend on the frame.
    np.testing.assert_allclose(np.linalg.eigvalsh(moved[0]), np.linalg.eigvalsh(COVARIANCE))


def test_a_missing_covariance_stays_missing_under_a_new_anchor():
    covariances = np.ma.array(np.stack((COVARIANCE, COVARIANCE)), mask=False)
    covariances[1] = np.ma.masked
    moved = _scene(covariances).reanchor((1.0, 2.0, 0.3)).ego.position_covariances_3d
    mask = np.ma.getmaskarray(moved)
    assert not mask[0].any() and mask[1].all()
    T4Scene.from_proto(_scene(moved).to_proto())  # still a valid column


@pytest.mark.parametrize(
    ("covariance", "message"),
    [
        (np.diag([np.nan, 1.0, 1.0]), "finite"),
        (np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), "symmetric"),
        (np.diag([1.0, -0.1, 1.0]), "positive semidefinite"),
        (np.array([[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), "positive semidefinite"),
        (np.ma.array(np.eye(3), mask=np.eye(3, dtype=bool)), "fully known or fully masked"),
    ],
)
def test_invalid_position_covariances_are_rejected_by_checked_codecs(covariance, message):
    scene = _scene(np.ma.stack((covariance, np.ma.array(np.eye(3)))))
    with pytest.raises(ValueError, match=message):
        scene.validate()
    with pytest.raises(ValueError, match=message):
        scene.to_proto()
    with pytest.raises(ValueError, match=message):
        T4Scene.from_proto(scene.to_proto(validate=False))


def test_a_rank_deficient_covariance_is_valid():
    # No uncertainty across the direction of travel, as a planar source reports it.
    _scene(np.stack((np.diag([0.09, 0.0, 0.0]), np.zeros((3, 3))))).validate()


def test_tensor_covariances_rotate_and_keep_their_gradient():
    torch = pytest.importorskip("torch")
    covariances = torch.tensor(np.stack((COVARIANCE, COVARIANCE)), requires_grad=True)
    yaw = 0.7
    moved = _scene(covariances).reanchor((3.0, -4.0, yaw)).ego.position_covariances_3d
    c, s = np.cos(yaw), np.sin(yaw)
    to_new = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    assert torch.is_tensor(moved) and moved.requires_grad
    np.testing.assert_allclose(
        moved[0].detach().numpy(), to_new @ COVARIANCE @ to_new.T, atol=1e-15
    )


def test_a_window_without_an_ego_observation_stays_readable():
    sequence = EgoSequence.from_statuses([None, EgoStatus(position_covariance_3d=np.eye(3))])
    scene = T4Scene(SceneMetadata("covariance"), np.array([0, 10]), 0, ego=sequence)
    scene.validate()
    scene.slice_time(0, 1).validate()
    window = T4Scene.from_proto(scene.to_proto(), rows=(0, 1))
    assert window.ego.at(0) is None


def test_the_covariance_is_the_last_field_of_the_ego_records():
    # Positional arguments of the earlier fields keep their meaning.
    assert EgoStatus(None, None, None, None, 0.25).tire_steering_angle == 0.25
    assert EgoSequence(None, None, None, None, np.zeros(2)).tire_steering_angles is not None
    for record in (EgoStatus, EgoSequence):
        assert list(record.__dataclass_fields__)[-1].startswith("position_covariance")
    assert list(T4Scene.__dataclass_fields__)[-2:] == ["start_poses_3d", "perception_output"]


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize(
    "covariance",
    [
        np.diag([1.0, 0.0, 1.0]),  # rank deficient: roundoff reaches the smallest eigenvalue
        np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.3], [0.1, 0.3, 1.0]]),
    ],
)
def test_float32_covariances_stay_serializable_under_new_anchors(covariance, device):
    torch = pytest.importorskip("torch")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    covariances = torch.tensor(
        np.stack((covariance, covariance)), dtype=torch.float32, device=device, requires_grad=True
    )
    scene = _scene(covariances)
    T4Scene.from_proto(scene.to_proto())
    for step in range(20):
        scene = scene.reanchor((0.3 * step, -0.1, 0.1 + 0.5 * step))
        moved = scene.ego.position_covariances_3d
        assert torch.is_tensor(moved) and moved.dtype == torch.float32 and moved.requires_grad
        assert moved.device == covariances.device
        assert torch.equal(moved, moved.swapaxes(-1, -2))
        T4Scene.from_proto(scene.to_proto())
    moved.square().sum().backward()
    assert torch.isfinite(covariances.grad).all()
