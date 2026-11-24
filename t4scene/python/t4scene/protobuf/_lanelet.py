"""Private codecs for already-loaded Lanelet2 maps in LOCAL_METERS resources.

The auxiliary Mercator projection exists only to preserve topology while native
OSM parsing/writing runs. Exact local coordinates are carried in node tags; this
module accepts only encoded resource bytes, with no file-path, projection
selection or geometry-selection API.
"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

if TYPE_CHECKING:
    from lanelet2.core import LaneletMap

_CENTERLINE_INVERTED = "devkit:centerline_inverted"


def _auxiliary_gps(projector, xyz):
    """Keep native OSM topology construction within micrometre projection error."""
    from lanelet2.core import BasicPoint3d

    if not all(map(math.isfinite, xyz)):
        raise ValueError("Map coordinates must be finite")
    gps = projector.reverse(BasicPoint3d(*xyz))
    back = projector.forward(gps)
    if not all(
        math.isfinite(v) and abs(v - source) <= 1e-6
        for v, source in zip((back.x, back.y), xyz[:2], strict=True)
    ):
        raise ValueError("Map coordinates exceed auxiliary Mercator projection precision")
    return gps


def _register_extensions():
    """Register Autoware regulatory elements (simple-lanelet2 ships them in-process).

    Stock Lanelet2 rejects their rule names, so a map using them fails to load
    without this. Importing the module is the registration; there is no shared
    library to locate.
    """
    import autoware_lanelet2_extension_python.regulatory_elements  # noqa: F401


def osm_bytes(native: LaneletMap) -> bytes:
    """Encode a map as OSM in local metres without modifying shared native primitives.

    Every node carries exact ``local_x``/``local_y``/``ele`` tags. ``lat``/``lon``
    are auxiliary Mercator values from origin (0, 0) that keep Lanelet2's boundary
    alignment and area assembly consistent; they are not real geolocation.
    """
    import lanelet2

    projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0, 0))
    coordinates = {
        point.id: _auxiliary_gps(projector, (point.x, point.y, point.z))
        for point in native.pointLayer
    }
    with TemporaryDirectory(prefix="t4scene-osm-") as directory:
        path = Path(directory) / "map.osm"
        errors = lanelet2.io.writeRobust(str(path), native, projector)
        if errors:
            raise ValueError(f"Lanelet2 OSM serialization failed: {errors[:3]}")
        root = ET.fromstring(path.read_bytes())
    for node in root.findall("node"):
        point = native.pointLayer[int(node.attrib["id"])]
        # Keep auxiliary geometry for Lanelet2's boundary alignment and area
        # construction. All-zero lat/lon would reverse lane directions at load.
        gps = coordinates[point.id]
        node.set("lat", repr(gps.lat))
        node.set("lon", repr(gps.lon))
        tags = {tag.attrib["k"]: tag for tag in node.findall("tag")}
        for name, value in zip(
            ("local_x", "local_y", "ele"), (point.x, point.y, point.z), strict=True
        ):
            tag = tags.get(name)
            if tag is None:
                tag = ET.SubElement(node, "tag", k=name)
            tag.set("v", repr(value))
    ways = {int(way.attrib["id"]): way for way in root.findall("way")}
    for relation in root.findall("relation"):
        member = relation.find("member[@role='centerline']")
        if member is None:
            continue
        line = native.laneletLayer[int(relation.attrib["id"])].centerline
        stored = [int(node.attrib["ref"]) for node in ways[int(member.attrib["ref"])].findall("nd")]
        desired = [point.id for point in line]
        if desired not in (stored, stored[::-1]):
            raise ValueError("OSM export changed custom centerline point IDs")
        tag = relation.find(f"tag[@k='{_CENTERLINE_INVERTED}']")
        if tag is None:
            tag = ET.SubElement(relation, "tag", k=_CENTERLINE_INVERTED)
        tag.set("v", "yes" if desired != stored else "no")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def load_osm(payload: bytes) -> LaneletMap:
    """Decode the explicit LOCAL_METERS representation without map loading policy."""
    import lanelet2

    root = ET.fromstring(payload)
    coordinates = {
        int(node.attrib["id"]): {
            tag.attrib["k"]: tag.attrib["v"]
            for tag in node.findall("tag")
            if tag.attrib["k"] in {"local_x", "local_y", "ele"}
        }
        for node in root.findall("node")
    }
    if any(
        not all(name in values for name in ("local_x", "local_y", "ele"))
        for values in coordinates.values()
    ):
        raise ValueError("LOCAL_METERS requires local_x/local_y/ele on every OSM node")
    projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0, 0))
    # Parsing assembles and aligns geometry before point coordinates can be
    # restored. Auxiliary GPS therefore represents the actual local geometry.
    for node in root.findall("node"):
        values = coordinates[int(node.attrib["id"])]
        gps = _auxiliary_gps(
            projector,
            (float(values["local_x"]), float(values["local_y"]), float(values["ele"])),
        )
        node.set("lat", repr(gps.lat))
        node.set("lon", repr(gps.lon))

    centerlines = {}
    for relation in root.findall("relation"):
        member = relation.find("member[@role='centerline']")
        direction = relation.find(f"tag[@k='{_CENTERLINE_INVERTED}']")
        if direction is None:
            if member is not None:
                raise ValueError("custom centerline requires direction")
            continue
        value = direction.get("v")
        if member is None or value not in {"yes", "no"}:
            raise ValueError("invalid custom centerline direction")
        centerlines[int(relation.attrib["id"])] = (
            int(member.attrib["ref"]),
            value == "yes",
        )
        relation.remove(direction)

    _register_extensions()
    with TemporaryDirectory(prefix="t4scene-local-osm-") as directory:
        path = Path(directory) / "map.osm"
        path.write_bytes(ET.tostring(root, encoding="utf-8"))
        native, errors = lanelet2.io.loadRobust(str(path), projector)
    if errors:
        raise ValueError(f"Lanelet2 map could not be loaded completely: {errors[:3]}")
    for point in native.pointLayer:
        values = coordinates[point.id]
        point.x, point.y, point.z = (
            float(values["local_x"]),
            float(values["local_y"]),
            float(values["ele"]),
        )
    for lane in native.laneletLayer:
        lane.resetCache()
    for lane_id, (line_id, inverted) in centerlines.items():
        line = native.lineStringLayer[line_id]
        native.laneletLayer[lane_id].centerline = (
            line.invert() if line.inverted() != inverted else line
        )
    # Rebuild native spatial indices after restoring exact point coordinates.
    rebuilt = lanelet2.core.LaneletMap()
    for name in (
        "pointLayer",
        "lineStringLayer",
        "polygonLayer",
        "regulatoryElementLayer",
        "laneletLayer",
        "areaLayer",
    ):
        for item in getattr(native, name):
            rebuilt.add(item)
    return rebuilt
