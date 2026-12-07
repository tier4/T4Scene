"""Encode tag records embedded in metadata or exchanged as a standalone collection."""

from t4scene.data.tag_set import Tag, TagGroup, TagInterval, TagTaxonomy, T4SceneTags
from t4scene.data.timestamps import as_int64
from ._generated import tags_pb2 as pb


def write_tags(tags, target):
    for tag in tags:
        item = target.add()
        for pair in tag.values:
            item.values.add(key=pair.key, value=pair.value)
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
        tags.append(
            TagGroup(
                tuple(Tag(pair.key, pair.value) for pair in item.values),
                item.at_ns if timing == "at_ns" else None,
                interval,
            )
        )
    return tags


def tag_set_to_proto(tags: T4SceneTags, *, validate: bool = True) -> pb.T4SceneTags:
    if validate:
        tags.validate()
    result = pb.T4SceneTags(scene_id=tags.scene_id)
    if tags.tag_taxonomy is not None:
        result.tag_taxonomy.version = tags.tag_taxonomy.version
        if tags.tag_taxonomy.description is not None:
            result.tag_taxonomy.description = tags.tag_taxonomy.description
    write_tags(tags.tags, result.tags)
    return result


def tag_set_from_proto(message: pb.T4SceneTags, *, validate: bool = True) -> T4SceneTags:
    taxonomy = message.tag_taxonomy
    result = T4SceneTags(
        message.scene_id,
        read_tags(message.tags),
        TagTaxonomy(
            taxonomy.version, taxonomy.description if taxonomy.HasField("description") else None
        )
        if message.HasField("tag_taxonomy")
        else None,
    )
    if validate:
        result.validate()
    return result
