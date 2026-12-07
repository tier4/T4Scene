"""One perception observation in the owning Scene axes."""

from dataclasses import dataclass

import numpy as np

from .array_ops import Array, validate_snapshot, contains_tensor, to_numpy
from .objects import Annotations


@dataclass(slots=True)
class PerceptionOutput:
    objects: Annotations
    label_probabilities: Array | None = None
    existence_probabilities: Array | None = None

    @validate_snapshot
    def validate(self):
        self.objects.validate()
        for column in (self.label_probabilities, self.existence_probabilities):
            if column is None:
                continue
            values = np.ma.asarray(column)
            if values.shape != (len(self.objects),) or values.dtype.kind != "f":
                raise ValueError("perception probabilities require one float per object")
            known = values.compressed()
            if not ((known >= 0) & (known <= 1)).all():
                raise ValueError("perception probabilities must be in [0, 1]")

    def to_proto(self, *, validate=True):
        from t4scene.protobuf import perception_output_pb2
        from t4scene.protobuf.blocks import write_block

        value = to_numpy(self, detach=True, copy_arrays=False) if contains_tensor(self) else self
        if validate:
            value.validate()
        message = perception_output_pb2.PerceptionOutput()
        write_block(value, message)
        return message

    @classmethod
    def from_proto(cls, message, *, validate=True):
        from t4scene.protobuf.blocks import read_block

        if not message.HasField("objects"):
            raise ValueError("perception output requires an objects batch")
        value = read_block(message, cls)
        if validate:
            value.validate()
        return value
