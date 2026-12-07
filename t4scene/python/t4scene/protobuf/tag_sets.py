"""Exchange time-ranged tag sets."""

from t4scene.data.tag_set import TagInterval, TagSet
from t4scene.data.timestamps import as_int64

from ._generated import t4_scene_pb2 as pb


def tag_set_to_proto(tags: TagSet, *, validate: bool = True) -> pb.TagSet:
    """Encode a tag set. ``validate=False`` skips the semantic checks."""
    if validate:
        tags.validate()
    result = pb.TagSet()
    for key, value in tags.sample:
        result.sample.add(key=key, value=value)
    for interval in tags.intervals:
        record = result.intervals.add(
            start_ns=as_int64(interval.start_ns, "tag interval start_ns"),
            end_ns=as_int64(interval.end_ns, "tag interval end_ns"),
        )
        for key, value in interval.tags:
            record.tags.add(key=key, value=value)
    return result


def tag_set_from_proto(message: pb.TagSet, *, validate: bool = True) -> TagSet:
    """Decode a tag set. ``validate=False`` skips the semantic checks."""
    tags = TagSet(
        tuple((tag.key, tag.value) for tag in message.sample),
        [
            TagInterval(
                record.start_ns,
                record.end_ns,
                tuple((tag.key, tag.value) for tag in record.tags),
            )
            for record in message.intervals
        ],
    )
    if validate:
        tags.validate()
    return tags
