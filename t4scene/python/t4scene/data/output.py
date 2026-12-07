"""Validation shared by independently exchanged module results."""

from dataclasses import dataclass

from .timestamps import as_int64


@dataclass(slots=True)
class OutputProducer:
    name: str
    revision: str | None = None
    training_data: str | None = None


@dataclass(slots=True)
class OutputMetadata:
    scene_id: str
    producer: OutputProducer | None = None

    def to_proto(self):
        from t4scene.protobuf import common_pb2

        msg = common_pb2.OutputMetadata(scene_id=self.scene_id)
        if self.producer is not None:
            p = self.producer
            msg.producer.CopyFrom(
                common_pb2.OutputProducer(
                    name=p.name, revision=p.revision, training_data=p.training_data
                )
            )
        return msg

    @classmethod
    def from_proto(cls, msg):
        producer = None
        if msg.HasField("producer"):
            p = msg.producer
            producer = OutputProducer(
                p.name,
                p.revision if p.HasField("revision") else None,
                p.training_data if p.HasField("training_data") else None,
            )
        return cls(msg.scene_id, producer)

    def validate(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("output scene_id must be a nonempty string")
        if self.producer is not None:
            p = self.producer
            if (
                not isinstance(p, OutputProducer)
                or not isinstance(p.name, str)
                or not p.name
                or any(
                    x is not None and not (isinstance(x, str) and x)
                    for x in (p.revision, p.training_data)
                )
            ):
                raise ValueError("output producer fields must be nonempty")


def validate_output_keys(records, record_type):
    stamps = set()
    for record in records:
        if not isinstance(record, record_type):
            raise ValueError(f"expected {record_type.__name__} records")
        stamp = as_int64(record.timestamp_ns, "output timestamp_ns")
        if stamp in stamps:
            raise ValueError(f"duplicate {record_type.__name__} timestamp_ns")
        stamps.add(stamp)
