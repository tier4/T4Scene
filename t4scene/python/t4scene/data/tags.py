"""Public sample tags: nonempty key:value strings, split at the first colon."""


def normalize_tags(tags):
    if not isinstance(tags, (list, tuple)):
        raise ValueError("tags must be a list or tuple of key:value strings")
    result = []
    for tag in tags:
        if not isinstance(tag, str):
            raise ValueError("tags must contain key:value strings")
        key, separator, value = tag.partition(":")
        if not separator or not key or not value or key.strip() != key or value.strip() != value:
            raise ValueError(f"invalid key:value tag: {tag!r}")
        if tag not in result:
            result.append(tag)
    return tuple(result)
