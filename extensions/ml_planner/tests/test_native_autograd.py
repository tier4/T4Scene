"""Check derivatives of the installed C++ model features along rigid pose changes."""

from dataclasses import replace
from os import environ

import numpy as np
import pytest
from scene_cases import ANCHOR, make_scene

torch = pytest.importorskip("torch")
if environ.get("T4SCENE_REQUIRE_NATIVE") == "1":
    import _t4scene_ml_planner_native  # noqa: F401
else:
    pytest.importorskip("_t4scene_ml_planner_native")

from t4scene_ml_planner import prepare_scene  # noqa: E402


def numeric(value: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.ma.filled(value, 0.0), dtype=torch.float64)


def shift_pose(pose, dx, dy, yaw):
    c, s = yaw.cos(), yaw.sin()
    z, one = torch.zeros_like(yaw), torch.ones_like(yaw)
    rotation = torch.stack((c, -s, z, s, c, z, z, z, one)).reshape(3, 3)
    translation = pose[:3, 3] + torch.stack((dx, dy, z))
    return torch.cat((torch.cat((pose[:3, :3] @ rotation, translation[:, None]), 1), pose[3:]))


def replace_row(values, row, data):
    return torch.cat((values[:row], data[None], values[row + 1 :]))


def shifted_ego(scene, delta):
    ego = scene.ego
    pose = numeric(ego.poses_3d)
    pose = replace_row(pose, ANCHOR, shift_pose(pose[ANCHOR], *delta[:3]))
    previous = ANCHOR - 2
    pose = replace_row(pose, previous, shift_pose(pose[previous], *delta[3:6]))
    speed = numeric(ego.velocities_3d)
    omega = numeric(ego.angular_velocities_3d)
    steer = numeric(ego.tire_steering_angles)
    speed = replace_row(speed, ANCHOR, speed[ANCHOR] + delta[6] * speed.new_tensor((1, 0, 0)))
    steer = replace_row(steer, ANCHOR, steer[ANCHOR] + delta[7])
    omega = replace_row(omega, previous, omega[previous] + delta[8] * omega.new_tensor((0, 0, 1)))
    return replace(
        ego,
        poses_3d=pose,
        velocities_3d=speed,
        angular_velocities_3d=omega,
        tire_steering_angles=steer,
    )


@pytest.mark.parametrize("normalized", [False, True])
def test_ego_pose_and_motion_vjp_against_finite_differences(normalized):
    scene = make_scene("registered_urban")
    window = prepare_scene(scene)
    initial = torch.tensor(
        [0.37, 0.16, 0.043, 0.08, -0.09, 0.03, 0.18, 0.013, -0.07],
        dtype=torch.float64,
        requires_grad=True,
    )

    def objective(state):
        features = window.build_inputs(
            ego=shifted_ego(scene, state), normalize=normalized, backend="torch"
        ).tensors
        # Pick continuous, non-padded fields from both state-feedback paths.
        return sum(
            (
                features["ego_agent_past"][-3, :]
                .double()
                .dot(state.new_tensor([0.7, -0.8, 0.2, -0.5, 0.0, 0.0, 0.0])),
                features["ego_agent_past"][-1, 4:6].double().dot(state.new_tensor([0.6, -0.4])),
                features["neighbor_agents_past"][0, -1, :]
                .double()
                .dot(state.new_tensor([0.5, 0.0, -0.3, 0.2])),
                features["goal_pose"].double().dot(state.new_tensor([-0.6, 0.5, 0.0, 0.3])),
                features["lanes"][0, 3].double().dot(state.new_tensor([0.06, -0.1, 0.04, 0.09])),
                features["route_waypoints"][3]
                .double()
                .dot(state.new_tensor([0.3, 0.9, -0.2, 0.2])),
            )
        )

    (derivative,) = torch.autograd.grad(objective(initial), initial)
    eps = 2e-3  # Float32 output quantization dominates smaller differences.
    with torch.no_grad():
        basis = torch.eye(initial.numel(), dtype=initial.dtype)
        numerical = torch.stack(
            [
                (objective(initial + eps * direction) - objective(initial - eps * direction))
                / (2 * eps)
                for direction in basis
            ]
        )
    assert torch.isfinite(derivative).all()
    assert torch.all(torch.abs(derivative[:8]) > 1e-5)
    torch.testing.assert_close(derivative, numerical, atol=2e-3, rtol=2e-3)
