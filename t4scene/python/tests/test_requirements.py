from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.requirements import SceneRequirements


def test_declaration_snapshots_fields_and_prefers_required_reads():
    fields = {"lidar", "model_data"}
    req = SceneRequirements(fields=fields, optional_fields={"goal", "lidar"})
    fields.clear()
    assert req.fields == {"lidar", "model_data"}
    assert req.optional_fields == {"goal"}
    assert req.requested_fields == {"lidar", "model_data", "goal"}
    with pytest.raises(FrozenInstanceError):
        req.future_frames = 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fields": {"routes"}},
        {"optional_fields": {"goal_poses_3d"}},
        {"history_frames": -1},
        {"future_frames": -1},
        {"history_frames": True},
        {"future_frames": 1.5},
    ],
)
def test_invalid_declaration(kwargs):
    with pytest.raises(ValueError):
        SceneRequirements(**kwargs)


def test_reference_rows_exclude_current_and_are_independent_of_observations():
    scene = T4Scene(SceneMetadata("read"), np.array([10, 20, 30]), current_index=1)
    scene.lidar = [None, None, None]
    scene.model_data = {}
    req = SceneRequirements(
        fields={"lidar", "model_data"}, optional_fields={"goal"}, history_frames=1, future_frames=1
    )
    req.validate(scene)
    for anchor, message in [(0, "history 0/1"), (2, "future 0/1")]:
        scene.current_index = anchor
        with pytest.raises(ValueError, match=message):
            req.validate(scene)
    scene.current_index = 3
    with pytest.raises(ValueError, match="current_index"):
        SceneRequirements().validate(scene)


def test_goal_accepts_a_masked_column():
    scene = T4Scene(SceneMetadata("goal"), np.array([10]), current_index=0)
    req = SceneRequirements(fields={"goal"})
    scene.goal_poses_3d = np.ma.masked_all((1, 4, 4))
    req.validate(scene)
    scene.goal_poses_3d = None
    with pytest.raises(ValueError, match="missing Scene fields: goal, route"):
        SceneRequirements(fields={"goal", "route"}).validate(scene)


def test_field_members_name_a_scene_member_for_every_field():
    from dataclasses import fields as dataclass_fields

    from t4scene.requirements import FIELD_MEMBERS

    members = {field.name for field in dataclass_fields(T4Scene)}
    from t4scene import SceneOutput

    output_members = {field.name for field in dataclass_fields(SceneOutput)}
    for path in FIELD_MEMBERS.values():
        root, _, child = path.partition(".")
        if child:
            assert root == "current_output" and isinstance(getattr(T4Scene, root), property)
            assert child in output_members
        else:
            assert root in members
