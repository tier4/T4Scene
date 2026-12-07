"""Independent perception and planning timelines for one Scene."""

from dataclasses import dataclass, field
from typing import Sequence

from .perception import PerceptionOutput
from .plan import PlanningOutput
from .timestamps import as_int64


@dataclass(slots=True)
class T4SceneOutputs:
    scene_id: str
    perception_outputs: Sequence[PerceptionOutput] = field(default_factory=list)
    planning_outputs: Sequence[PlanningOutput] = field(default_factory=list)

    def _validate_keys(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("output scene_id must be a nonempty string")
        for records, record_type in (
            (self.perception_outputs, PerceptionOutput),
            (self.planning_outputs, PlanningOutput),
        ):
            timestamps = set()
            for record in records:
                if not isinstance(record, record_type):
                    raise ValueError(f"expected {record_type.__name__} records")
                stamp = as_int64(record.timestamp_ns, "output timestamp_ns")
                if stamp in timestamps:
                    raise ValueError(f"duplicate {record_type.__name__} timestamp_ns")
                timestamps.add(stamp)

    def validate(self):
        self._validate_keys()
        for records in (self.perception_outputs, self.planning_outputs):
            for record in records:
                record.validate()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import output_pb2

        if validate:
            self._validate_keys()
        return output_pb2.T4SceneOutputs(
            scene_id=self.scene_id,
            perception_outputs=[r.to_proto(validate=validate) for r in self.perception_outputs],
            planning_outputs=[r.to_proto(validate=validate) for r in self.planning_outputs],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True):
        batch = cls(
            message.scene_id,
            [PerceptionOutput.from_proto(r, validate=validate) for r in message.perception_outputs],
            [PlanningOutput.from_proto(r, validate=validate) for r in message.planning_outputs],
        )
        if validate:
            batch._validate_keys()
        return batch
