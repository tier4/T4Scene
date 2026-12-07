"""Exchange time-ranged tag sets."""

from t4scene.data.tag_set import TagInterval, TagSet
from t4scene.data.timestamps import as_int64

from ._generated import t4_scene_pb2 as pb


def tag_set_to_proto(tags: TagSet, *, validate: bool = True) -> pb.TagSet:
    """Encode a tag set. ``validate=False`` skips the semantic checks."""
    if validate:
        tags.validate()
    # The source travels as its enum value name in lower case, as for annotations.
    entry = pb.TagSet.DESCRIPTOR.fields_by_name["source"].enum_type.values_by_name.get(
        str(tags.source).upper()
    )
    if entry is None or entry.number == 0:
        raise ValueError(f"unsupported tag set source: {tags.source!r}")
    result = pb.TagSet(
        source=entry.number, taxonomy_version=tags.taxonomy_version, vehicle_id=tags.vehicle_id
    )
    if tags.producer is not None:
        result.producer = tags.producer
    for interval in tags.intervals:
        record = result.intervals.add(
            start_ns=as_int64(interval.start_ns, "tag interval start_ns"),
            end_ns=as_int64(interval.end_ns, "tag interval end_ns"),
        )
        if interval.key_ns is not None:
            record.key_ns = as_int64(interval.key_ns, "tag interval key_ns")
        for key, value in interval.tags:
            record.tags.add(key=key, value=value)
    return result


def tag_set_from_proto(message: pb.TagSet, *, validate: bool = True) -> TagSet:
    """Decode a tag set. ``validate=False`` skips the semantic checks."""
    tags = TagSet(
        pb.AnnotationSequence.Source.Name(message.source).lower(),
        message.taxonomy_version,
        message.vehicle_id,
        [
            TagInterval(
                record.start_ns,
                record.end_ns,
                tuple((tag.key, tag.value) for tag in record.tags),
                record.key_ns if record.HasField("key_ns") else None,
            )
            for record in message.intervals
        ],
        message.producer if message.HasField("producer") else None,
    )
    if validate:
        tags.validate()
    return tags
