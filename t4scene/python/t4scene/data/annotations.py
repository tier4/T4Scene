"""Reference annotation sequences carried by a Scene."""

from dataclasses import dataclass

from .objects import ObjectAnnotationSequence


@dataclass(slots=True)
class AnnotationSequence:
    objects: ObjectAnnotationSequence | None = None
