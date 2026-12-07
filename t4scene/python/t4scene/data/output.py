"""Outputs associated with one input Scene and decision anchor."""

from dataclasses import dataclass, field
from typing import Sequence

from .array_ops import contains_tensor, to_numpy
from .perception import PerceptionOutput
from .plan import PlanningOutput
from .timestamps import as_int64


@dataclass(slots=True)
class SceneOutput:
    timestamp_ns: int
    perception_output: PerceptionOutput | None = None
    planning_output: PlanningOutput | None = None

    @classmethod
    def for_scene(cls, scene, *, perception_output=None, planning_output=None):
        return cls(
            int(scene.timestamps_ns[scene.current_index]),
            perception_output,
            planning_output,
        )

    def validate(self):
        anchor = as_int64(self.timestamp_ns, "output timestamp_ns")
        if self.planning_output is not None:
            self.planning_output.validate(anchor)
        if self.perception_output is not None:
            self.perception_output.validate()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import output_pb2
        from t4scene.protobuf.blocks import write_block
        from t4scene.protobuf.plans import write_planning

        value = to_numpy(self, detach=True, copy_arrays=False) if contains_tensor(self) else self
        if validate:
            value.validate()
        message = output_pb2.SceneOutput(
            timestamp_ns=as_int64(value.timestamp_ns, "output timestamp_ns"),
        )
        if value.perception_output is not None:
            write_block(value.perception_output, message.perception_output)
        if value.planning_output is not None:
            write_planning(value.planning_output, message.planning_output)
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        from t4scene.protobuf.plans import read_planning

        if not message.HasField("timestamp_ns"):
            raise ValueError("output timestamp_ns must be present")
        result = cls(
            message.timestamp_ns,
            PerceptionOutput.from_proto(message.perception_output, validate=False)
            if message.HasField("perception_output")
            else None,
            read_planning(message.planning_output) if message.HasField("planning_output") else None,
        )
        if validate:
            result.validate()
        return result


@dataclass(slots=True)
class T4SceneOutputs:
    """Results from one run on one Scene, indexed by anchor timestamp."""

    scene_id: str
    outputs: Sequence[SceneOutput] = field(default_factory=list)

    def __len__(self):
        return len(self.outputs)

    def find(self, scene, index=None) -> SceneOutput | None:
        index = scene.current_index if index is None else index
        if not 0 <= index < len(scene.timestamps_ns):
            return None
        if self.scene_id != scene.scene_metadata.scene_id:
            return None
        stamp = int(scene.timestamps_ns[index])

        def matches(row):
            return row.timestamp_ns == stamp

        if index < len(self.outputs) and matches(self.outputs[index]):
            return self.outputs[index]
        return next((row for row in self.outputs if matches(row)), None)

    def _validate_keys(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("output scene_id must be a nonempty string")
        keys = set()
        for output in self.outputs:
            if not isinstance(output, SceneOutput):
                raise ValueError("outputs requires SceneOutput records")
            key = as_int64(output.timestamp_ns, "output timestamp_ns")
            if key in keys:
                raise ValueError("one output per Scene anchor is allowed")
            keys.add(key)

    def validate(self):
        for output in self.outputs:
            output.validate()
        self._validate_keys()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import output_pb2

        message = output_pb2.T4SceneOutputs(scene_id=self.scene_id)
        for output in self.outputs:
            message.outputs.add().CopyFrom(output.to_proto(validate=validate))
        if validate:
            self._validate_keys()
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        outputs = cls(
            message.scene_id,
            [SceneOutput.from_proto(row, validate=validate) for row in message.outputs],
        )
        if validate:
            outputs._validate_keys()
        return outputs
