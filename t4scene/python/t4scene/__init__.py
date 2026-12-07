"""T4Scene data definitions and explicit wire exchange."""

from .scene_id import generate_scene_id
from .data.frame import T4Frame
from .data.array_ops import Array
from .data.scene import SceneMetadata, T4Scene

from .data.objects import ObjectSequence
from .data.output import OutputMetadata, OutputProducer
from .data.perception import PerceptionOutputs
from .data.plan import PlanningOutput, PlanningOutputs

from .data.timestamps import TimeInterval

__all__ = [
    "generate_scene_id",
    "TimeInterval",
    "ObjectSequence",
    "Array",
    "OutputMetadata",
    "OutputProducer",
    "PerceptionOutputs",
    "PlanningOutputs",
    "PlanningOutput",
    "SceneMetadata",
    "T4Frame",
    "T4Scene",
]
