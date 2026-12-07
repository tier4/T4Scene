"""Encode tag records embedded in metadata or exchanged as a standalone collection."""

from t4scene.data.tag_set import Tag, TagInterval, TagSet
from t4scene.data.timestamps import as_int64
from ._generated import t4_scene_pb2 as pb


def write_tags(tags, target):
    for tag in tags:
        item = target.add(key=tag.key, value=tag.value)
        if tag.at_ns is not None:
            if tag.interval is not None:
                raise ValueError("tag at_ns and interval are mutually exclusive")
            item.at_ns = as_int64(tag.at_ns, "tag at_ns")
        elif tag.interval is not None:
            interval = tag.interval
            item.interval.start_ns = as_int64(interval.start_ns, "tag interval start_ns")
            item.interval.end_ns = as_int64(interval.end_ns, "tag interval end_ns")
            if interval.key_ns is not None:
                item.interval.key_ns = as_int64(interval.key_ns, "tag interval key_ns")


def read_tags(records):
    tags = []
    for item in records:
        timing = item.WhichOneof("timing")
        interval = None
        if timing == "interval":
            value = item.interval
            interval = TagInterval(
                value.start_ns, value.end_ns, value.key_ns if value.HasField("key_ns") else None
            )
        tags.append(Tag(item.key, item.value, item.at_ns if timing == "at_ns" else None, interval))
    return tags


def tag_set_to_proto(tags: TagSet, *, validate: bool = True) -> pb.TagSet:
    if validate:
        tags.validate()
    result = pb.TagSet()
    write_tags(tags.tags, result.tags)
    return result


def tag_set_from_proto(message: pb.TagSet, *, validate: bool = True) -> TagSet:
    result = TagSet(read_tags(message.tags))
    if validate:
        result.validate()
    return result
