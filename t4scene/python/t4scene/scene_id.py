"""Stable producer-assigned IDs for immutable Scenes."""

from collections.abc import Mapping
from hashlib import sha256


def generate_scene_id(identity: Mapping[str, str]) -> str:
    """Hash the named inputs that uniquely determine the published Scene.

    Producers must include the version of the generator that built the Scene
    (for example, its Git commit). Change that version whenever a code change
    can alter the published Scene, even when the source and settings are identical.
    Include the source revision, window and relevant settings as stable UTF-8
    strings. Field order has no effect.
    """
    if not identity or "scene_id" in identity:
        raise ValueError("supply identity fields and exclude scene_id itself")
    digest = sha256(b"t4scene.scene-id.v1\0")
    for key in sorted(identity):
        if not key:
            raise ValueError("identity field names must be nonempty")
        for item in (key, identity[key]):
            data = item.encode("utf-8")
            digest.update(str(len(data)).encode("ascii") + b":")
            digest.update(data)
    return digest.hexdigest()
