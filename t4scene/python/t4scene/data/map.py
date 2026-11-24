"""Shared native Lanelet2 geometry and registration in the Scene's world."""

from __future__ import annotations

from dataclasses import dataclass, field

from typing import TYPE_CHECKING

from .array_ops import Array, planar_origin, validate_snapshot, validate_transform

if TYPE_CHECKING:
    from lanelet2.core import LaneletMap


@dataclass(eq=False, kw_only=True)
class _Registration:
    map_id: str | None = None  # Optional source identity, independent of the resource hash.
    # [3] map-to-world x, y (metres), yaw (radians).
    global_origin: Array | None = field(default=None, metadata={"preserve_torch_precision": True})
    # [4,4] map-to-world rigid transform.
    global_origin_3d: Array | None = field(
        default=None, metadata={"preserve_torch_precision": True}
    )
    scope: str  # "full" supplied map or "local" subset.
    has_elevation: bool  # Whether resource z coordinates represent observed elevation.

    def _validate_registration(self) -> None:
        if self.map_id is not None and not isinstance(self.map_id, str):
            raise ValueError("map_id must be a string or None")
        if self.scope not in {"full", "local"}:
            raise ValueError("map scope must be full or local")
        if not isinstance(self.has_elevation, bool):
            raise ValueError("map has_elevation must be a boolean")
        if self.global_origin is not None:
            planar_origin(self.global_origin, "global_origin")
        validate_transform(self.global_origin_3d, "map global_origin_3d")


@dataclass(eq=False)
class MapData(_Registration):
    """Loaded geometry. Treat the native graph as read-only while it is shared."""

    lanelet_map: LaneletMap

    @validate_snapshot
    def validate(self) -> None:
        from lanelet2.core import LaneletMap

        if not isinstance(self.lanelet_map, LaneletMap):
            raise TypeError("lanelet_map must be a native LaneletMap")
        self._validate_registration()


@dataclass(eq=False)
class MapReference(_Registration):
    """Unresolved geometry in a reference-only Scene decoded without a resource store."""

    sha256: str

    @validate_snapshot
    def validate(self) -> None:
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.sha256)
        ):
            raise ValueError("map sha256 must contain 64 lowercase hexadecimal digits")
        self._validate_registration()


def map_to_scene(scene_or_frame):
    """Map-to-Scene 4x4 transform in metres, using either a loaded map or a reference."""
    from ._coordinates import relative_registration

    if scene_or_frame.map is None:
        raise ValueError("map_to_scene requires a map registration")
    return relative_registration(scene_or_frame, scene_or_frame.map)


def traffic_light_group_ids(map_data: MapData, lane_id: int) -> list[int]:
    """Traffic light regulatory IDs attached to a lane, in map order."""
    if not isinstance(map_data, MapData):
        raise ValueError("traffic_light_group_ids requires a loaded map")
    lane = map_data.lanelet_map.laneletLayer[lane_id]
    return [
        reg.id
        for reg in lane.regulatoryElements
        if "subtype" in reg.attributes and reg.attributes["subtype"] == "traffic_light"
    ]
