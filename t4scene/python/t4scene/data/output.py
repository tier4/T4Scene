"""Identity, validation and decoding shared by per-Scene module outputs."""

from collections.abc import Sequence
from dataclasses import dataclass

from .timestamps import as_int64


@dataclass(slots=True)
class OutputProducer:
    name: str
    revision: str | None = None


@dataclass(slots=True)
class _OutputMetadata:
    scene_id: str
    producer: OutputProducer | None = None

    def _write_identity(self, msg):
        from t4scene.protobuf import common_pb2

        msg.scene_id = self.scene_id
        if self.producer is not None:
            p = self.producer
            msg.producer.CopyFrom(common_pb2.OutputProducer(name=p.name, revision=p.revision))

    @classmethod
    def from_proto(cls, msg):
        return cls(msg.scene_id, cls._read_producer(msg))

    @staticmethod
    def _read_producer(msg):
        producer = None
        if msg.HasField("producer"):
            p = msg.producer
            producer = OutputProducer(p.name, p.revision if p.HasField("revision") else None)
        return producer

    def validate(self):
        if not isinstance(self.scene_id, str) or not self.scene_id:
            raise ValueError("output scene_id must be a nonempty string")
        if self.producer is not None:
            p = self.producer
            if (
                not isinstance(p, OutputProducer)
                or not isinstance(p.name, str)
                or not p.name
                or (p.revision is not None and (not isinstance(p.revision, str) or not p.revision))
            ):
                raise ValueError("output producer fields must be nonempty")


def validate_output_keys(records, record_type):
    if not isinstance(records, Sequence):
        raise ValueError("outputs must be a reusable sequence of records")
    stamps = set()
    for record in records:
        if not isinstance(record, record_type):
            raise ValueError(f"expected {record_type.__name__} records")
        stamp = as_int64(record.timestamp_ns, "output timestamp_ns")
        if stamp in stamps:
            raise ValueError(f"duplicate {record_type.__name__} timestamp_ns")
        stamps.add(stamp)


def validate_output_header(batch, metadata_type, record_type):
    validate_output_keys(batch.outputs, record_type)
    if not isinstance(batch.meta, metadata_type):
        raise ValueError(f"expected {metadata_type.__name__}")
    batch.meta.validate()


def read_outputs(batch_type, message, metadata_type, record_type, *, validate):
    """Require Scene identity on the wire and let the batch validate its rows together."""
    if not message.HasField("meta"):
        raise ValueError("output meta is required")
    batch = batch_type(
        metadata_type.from_proto(message.meta),
        [record_type.from_proto(row, validate=False) for row in message.outputs],
    )
    if validate:
        batch.validate()
    return batch
