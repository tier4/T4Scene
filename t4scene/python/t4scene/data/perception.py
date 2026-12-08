"""One perception observation in the owning Scene axes."""

from dataclasses import dataclass, field
from typing import Generic, Sequence, TypeVar

from .output import _OutputMetadata, validate_output_keys

import numpy as np

from .array_ops import Array, validate_snapshot, contains_tensor, to_numpy
from .timestamps import as_int64
from .objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    PolygonObjects,
    validate_source_label_names,
)


Geometry = TypeVar("Geometry", BoxObjects, CylinderObjects, PolygonObjects)


@dataclass(slots=True)
class Detections(Generic[Geometry]):
    objects: Geometry
    label_probabilities: Array | None = None
    existence_probabilities: Array | None = None

    def validate_scores(self):
        if self.objects is None:
            raise ValueError("detection group requires objects")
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

    def as_objects(self, *, source_label_names: dict[int, str]) -> Objects:
        return Objects(
            boxes=self.boxes.objects if self.boxes else None,
            cylinders=self.cylinders.objects if self.cylinders else None,
            polygons=self.polygons.objects if self.polygons else None,
            timestamp_ns=as_int64(self.timestamp_ns, "perception timestamp_ns"),
            source_label_names=dict(source_label_names),
        )

    def validate(self):
        # Its batch owns the ID-to-name map.
        self._validate(None)

    @validate_snapshot
    def _validate(self, source_label_names):
        # Validate against the batch vocabulary without copying it for every row.
        self.as_objects(source_label_names={})._validate_groups(source_label_names)
        for group in (self.boxes, self.cylinders, self.polygons):
            if group is not None:
                group.validate_scores()

    def to_proto(self, *, validate=True):
        return self._to_proto(validate=validate, source_label_names=None)

    def _to_proto(self, *, validate, source_label_names):
        from t4scene.protobuf import perception_output_pb2
        from t4scene.protobuf.blocks import write_block

        value = to_numpy(self, detach=True, copy_arrays=False) if contains_tensor(self) else self
        if validate:
            value._validate(source_label_names)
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
class PerceptionOutputMetadata(_OutputMetadata):
    source_label_names: dict[int, str] = field(default_factory=dict)

    def validate(self):
        _OutputMetadata.validate(self)
        validate_source_label_names(self.source_label_names)

    def to_proto(self):
        from t4scene.protobuf import perception_output_pb2

        msg = perception_output_pb2.PerceptionOutputMetadata(
            source_label_names=self.source_label_names
        )
        self._write_identity(msg)
        return msg

    @classmethod
    def from_proto(cls, msg):
        return cls(msg.scene_id, cls._read_producer(msg), dict(msg.source_label_names))


@dataclass(slots=True)
class PerceptionOutputs:
    """Module outputs for one input Scene."""

    meta: PerceptionOutputMetadata
    outputs: Sequence[PerceptionOutput] = field(default_factory=list)

    def _validate_header(self):
        validate_output_keys(self.outputs, PerceptionOutput)
        if not isinstance(self.meta, PerceptionOutputMetadata):
            raise ValueError("expected PerceptionOutputMetadata")
        self.meta.validate()

    def validate(self):
        self._validate_header()
        for row in self.outputs:
            row._validate(self.meta.source_label_names)

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import perception_output_pb2

        if validate:
            self._validate_header()
        return perception_output_pb2.PerceptionOutputs(
            meta=self.meta.to_proto(),
            outputs=[
                row._to_proto(validate=validate, source_label_names=self.meta.source_label_names)
                for row in self.outputs
            ],
        )

    @classmethod
    def from_proto(cls, message, *, validate=True):
        if not message.HasField("meta"):
            raise ValueError("output meta is required")
        batch = cls(
            PerceptionOutputMetadata.from_proto(message.meta),
            [PerceptionOutput.from_proto(row, validate=False) for row in message.outputs],
        )
        if validate:
            batch.validate()
        return batch
