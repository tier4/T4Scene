"""Outputs associated with one input Scene and decision anchor."""

from dataclasses import dataclass, field
from typing import Sequence

from ._attributes import validate_attributes
from .array_ops import contains_tensor, to_numpy
from .perception import PerceptionOutput
from .plan import PlanningOutput
from .timestamps import as_int64


@dataclass(slots=True)
class SceneOutput:
    scene_id: str
    timestamp_ns: int
    perception_output: PerceptionOutput | None = None
    planning_output: PlanningOutput | None = None
    attributes: dict[str, str] = field(default_factory=dict, kw_only=True)

    @classmethod
    def for_scene(cls, scene, *, perception_output=None, planning_output=None, attributes=None):
        return cls(
            scene.scene_metadata.scene_id,
            int(scene.timestamps_ns[scene.current_index]),
            perception_output,
            planning_output,
            attributes={} if attributes is None else attributes.copy(),
        )

    def is_for(self, scene) -> bool:
        return self.scene_id == scene.scene_metadata.scene_id and self.timestamp_ns == int(
            scene.timestamps_ns[scene.current_index]
        )

    def validate(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("output scene_id must be a nonempty string")
        validate_attributes(self.attributes)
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
            scene_id=value.scene_id,
            timestamp_ns=as_int64(value.timestamp_ns, "output timestamp_ns"),
            attributes=value.attributes,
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
            message.scene_id,
            message.timestamp_ns,
            PerceptionOutput.from_proto(message.perception_output, validate=False)
            if message.HasField("perception_output")
            else None,
            read_planning(message.planning_output) if message.HasField("planning_output") else None,
            attributes=dict(message.attributes),
        )
        if validate:
            result.validate()
        return result


@dataclass(slots=True)
class SceneOutputs:
    """A collection keyed by input Scene ID and anchor within one source of Scenes."""

    outputs: Sequence[SceneOutput] = field(default_factory=list)

    def __len__(self):
        return len(self.outputs)

    def find(self, scene, index=None) -> SceneOutput | None:
        index = scene.current_index if index is None else index
        if not 0 <= index < len(scene.timestamps_ns):
            return None
        scene_id = scene.scene_metadata.scene_id
        stamp = int(scene.timestamps_ns[index])

        def matches(row):
            return row.scene_id == scene_id and row.timestamp_ns == stamp

        if index < len(self.outputs) and matches(self.outputs[index]):
            return self.outputs[index]
        return next((row for row in self.outputs if matches(row)), None)

    def validate_for(self, scene):
        self.validate()
        times = {int(t) for t in scene.timestamps_ns}
        for row in self.outputs:
            if row.scene_id != scene.scene_metadata.scene_id or row.timestamp_ns not in times:
                raise ValueError("output must match the Scene ID and a frame timestamp")
            if row.perception_output is not None:
                row.perception_output.objects.validate_labels(scene.scene_metadata.label_taxonomy)

    def _validate_keys(self):
        keys = set()
        for output in self.outputs:
            if not isinstance(output, SceneOutput):
                raise ValueError("outputs requires SceneOutput records")
            key = (output.scene_id, as_int64(output.timestamp_ns, "output timestamp_ns"))
            if key in keys:
                raise ValueError("one output per Scene anchor is allowed")
            keys.add(key)

    def validate(self):
        for output in self.outputs:
            output.validate()
        self._validate_keys()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import output_pb2

        message = output_pb2.SceneOutputs()
        for output in self.outputs:
            message.outputs.add().CopyFrom(output.to_proto(validate=validate))
        if validate:
            self._validate_keys()
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        outputs = cls([SceneOutput.from_proto(row, validate=validate) for row in message.outputs])
        if validate:
            outputs._validate_keys()
        return outputs
