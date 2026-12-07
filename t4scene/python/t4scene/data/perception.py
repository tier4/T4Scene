"""One perception observation in the owning Scene axes."""

from dataclasses import dataclass, field
from typing import Sequence

from .output import OutputMetadata, check_scene_digest, validate_output_keys

import numpy as np

from .array_ops import Array, validate_snapshot, contains_tensor, to_numpy
from .timestamps import as_int64
from .objects import BoxObjects, CylinderObjects, Objects, PolygonObjects
from typing import Generic, TypeVar


Geometry = TypeVar("Geometry", BoxObjects, CylinderObjects, PolygonObjects)


@dataclass(slots=True)
class Detections(Generic[Geometry]):
    objects: Geometry
    label_probabilities: Array | None = None
    existence_probabilities: Array | None = None

    def validate_scores(self):
        for column in (self.label_probabilities, self.existence_probabilities):
            if column is None:
                continue
            values = np.ma.asarray(column)
            if values.shape != (len(self.objects),) or values.dtype.kind != "f":
                raise ValueError(
                    "perception probabilities require one float per object in the group"
                )
            known = values.compressed()
            if not ((known >= 0) & (known <= 1)).all():
                raise ValueError("perception probabilities must be in [0, 1]")


@dataclass(slots=True)
class PerceptionOutput:
    timestamp_ns: int
    boxes: Detections[BoxObjects] | None = None
    cylinders: Detections[CylinderObjects] | None = None
    polygons: Detections[PolygonObjects] | None = None

    def as_objects(self) -> Objects:
        return Objects(
            boxes=self.boxes.objects if self.boxes else None,
            cylinders=self.cylinders.objects if self.cylinders else None,
            polygons=self.polygons.objects if self.polygons else None,
            timestamp_ns=self.timestamp_ns,
        )

    @validate_snapshot
    def validate(self):
        as_int64(self.timestamp_ns, "perception timestamp_ns")
        geometry = self.as_objects()
        geometry.validate()
        geometry.validate_labels()
        for group in (self.boxes, self.cylinders, self.polygons):
            if group is not None:
                group.validate_scores()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import perception_output_pb2
        from t4scene.protobuf.blocks import write_block

        value = to_numpy(self, detach=True, copy_arrays=False) if contains_tensor(self) else self
        if validate:
            value.validate()
        message = perception_output_pb2.PerceptionOutput()
        message.timestamp_ns = as_int64(value.timestamp_ns, "perception timestamp_ns")
        write_block(value, message, exclude=("timestamp_ns",))
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        from t4scene.protobuf.blocks import read_block

        if not message.HasField("timestamp_ns"):
            raise ValueError("perception timestamp_ns must be present")
        value = read_block(message, cls)
        if validate:
            value.validate()
        return value


@dataclass(slots=True)
class PerceptionOutputs:
    """Module outputs for one input Scene."""

    meta: OutputMetadata
    outputs: Sequence[PerceptionOutput] = field(default_factory=list)

    def validate(self):
        validate_output_keys(self.outputs, PerceptionOutput)
        self.meta.validate()
        for row in self.outputs:
            row.validate()

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import perception_output_pb2

        if validate:
            validate_output_keys(self.outputs, PerceptionOutput)
            self.meta.validate()
        return perception_output_pb2.PerceptionOutputs(
            meta=self.meta.to_proto(),
            outputs=[row.to_proto(validate=validate) for row in self.outputs],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True, expected_scene_sha256=None):
        if not message.HasField("meta"):
            raise ValueError("output meta is required")
        meta = OutputMetadata.from_proto(message.meta)
        check_scene_digest(meta, expected_scene_sha256)
        if validate:
            meta.validate()
        batch = cls(
            meta,
            [PerceptionOutput.from_proto(row, validate=validate) for row in message.outputs],
        )
        if validate:
            validate_output_keys(batch.outputs, PerceptionOutput)
        return batch
