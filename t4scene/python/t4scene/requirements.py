"""Consumer-declared Scene block and frame coverage."""

from collections.abc import Set
from dataclasses import dataclass

from .data.scene import T4Scene
from .data.timestamps import validate_current_index


# The public read name of each Scene block and the T4Scene member that holds it.
FIELD_MEMBERS = {
    "ego": "ego",
    "output": "outputs",
    "outputs": "outputs",
    "perception_output": "current_output.perception_output",
    "planning_output": "current_output.planning_output",
    "annotations": "object_annotations",
    "object_annotations": "object_annotations",
    "map": "map",
    "route": "routes",
    "traffic_lights": "traffic_lights",
    "cameras": "cameras",
    "lidar": "lidar",
    "goal": "goal_poses_3d",
    "start": "start_poses_3d",
    "model_data": "model_data",
}


@dataclass(frozen=True, kw_only=True)
class SceneRequirements:
    """Required and optional Scene blocks and minimum rows before and after the anchor."""

    fields: Set[str] = frozenset()
    optional_fields: Set[str] = frozenset()
    history_frames: int = 0
    future_frames: int = 0

    def __post_init__(self) -> None:
        fields = frozenset(self.fields)
        optional_fields = frozenset(self.optional_fields)
        unknown = (fields | optional_fields) - FIELD_MEMBERS.keys()
        if unknown:
            raise ValueError(f"Unknown scene fields: {sorted(unknown, key=repr)}")
        for count in (self.history_frames, self.future_frames):
            if type(count) is not int or count < 0:
                raise ValueError("Scene requirement frame counts must be nonnegative integers")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "optional_fields", optional_fields - fields)

    @property
    def requested_fields(self) -> frozenset[str]:
        """Blocks to request from the source, including optional observations."""
        return frozenset(self.fields).union(self.optional_fields)

    def validate(self, scene: T4Scene) -> None:
        """Check frame coverage and required block presence."""
        count = len(scene.timestamps_ns)
        validate_current_index(scene.current_index, count)
        history = int(scene.current_index)
        future = count - history - 1
        if history < self.history_frames or future < self.future_frames:
            raise ValueError(
                "Scene does not cover required history/future frames: "
                f"history {history}/{self.history_frames}, "
                f"future {future}/{self.future_frames} (available/required)"
            )

        def present(name):
            value = scene
            for member in FIELD_MEMBERS[name].split("."):
                value = getattr(value, member, None)
            return value is not None

        missing = sorted(name for name in self.fields if not present(name))
        if missing:
            noun = "field" if len(missing) == 1 else "fields"
            raise ValueError(f"missing Scene {noun}: {', '.join(missing)}")
