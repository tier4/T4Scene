"""Private codecs for already-loaded Lanelet2 maps in LOCAL_METERS resources.

The auxiliary Mercator projection exists only to preserve topology while native
OSM parsing/writing runs. Exact local coordinates are carried in node tags; this
module accepts only encoded resource bytes, with no file-path, projection
selection or geometry-selection API. Lanelet2 alone reads and writes standard
primitives; a map using rules that Lanelet2 does not ship needs those rules registered
before decoding (see ``t4scene.autoware``).
"""

from __future__ import annotations

import math
import re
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


# The exporter's own text (``osm_bytes``) is ElementTree's output of fixed shape. Only a payload
# that matches this grammar line by line and node by node takes the fast path below; the
# original ElementTree path decodes everything else and raises its errors.
_NUM = rb"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
_TEXT = rb"[A-Za-z0-9_ :./,;()+\-]*"
_HEADS = (
    b"<?xml version='1.0' encoding='utf-8'?>\n",
    b"<?xml version='1.0' encoding='utf-8'?>\n\n",
)
_ROOT = b'<osm version="0.6" upload="false" generator="lanelet2">\n'
# A node carries ``ele``, ``local_x`` and ``local_y`` plus any other tags, one per line. The
# exporter appends the coordinate tags a node lacked inline after its last line.
_TAG = rb'<tag k="' + _TEXT + rb'" v="' + _TEXT + rb'" />'
_NODE = re.compile(
    rb'  <node id="(\d+)" visible="true" version="1" lat="('
    + _NUM
    + rb')" lon="('
    + _NUM
    + rb')">\n'
    rb"((?:    " + _TAG + rb"\n)*)"
    rb"(?:  </node>|  ((?:" + _TAG + rb")+)</node>)\n"
)
_NODE_TAG = re.compile(rb'<tag k="([^"]*)" v="([^"]*)" />')
_NUM_ONLY = re.compile(_NUM)
_COORDINATES = (b"local_x", b"local_y", b"ele")


class _Declined(Exception):
    pass


# Ways and relations whole, from their opening line to their own closing line, so an element
# that is not closed, or closed by the other kind, leaves text behind and is declined.
_OTHER = re.compile(
    rb'  <way id="\d+" visible="true" version="1">\n'
    rb'(?:    <nd ref="\d+" />\n|    ' + _TAG + rb"\n)*"
    rb"  </way>\n"
    rb'|  <relation id="\d+" visible="true" version="1">\n'
    rb'(?:    <member type="(?:node|way|relation)" ref="\d+" role="' + _TEXT + rb'" />\n'
    rb"|    " + _TAG + rb"\n)*"
    rb"  </relation>\n"
)


# A lanelet with a custom centerline: the exporter appends the direction tag inline after the
# last line, so the whole relation is matched and the tag cut out, as ElementTree's removal does.
_CENTERLINE = re.compile(
    rb'(  <relation id="(\d+)" visible="true" version="1">\n)'
    rb'((?:    <member type="(?:node|way|relation)" ref="\d+" role="' + _TEXT + rb'" />\n'
    rb"|    " + _TAG + rb"\n)*)"
    rb'  <tag k="' + re.escape(_CENTERLINE_INVERTED.encode()) + rb'" v="(yes|no)" />'
    rb"</relation>\n"
)
_CENTERLINE_MEMBER = re.compile(rb'<member type="way" ref="(\d+)" role="centerline" />')


def _load_exported(payload: bytes):
    """Decode text that ``osm_bytes`` wrote without an ElementTree round trip, else None.

    For such text the round trip only restores the same bytes, so the exact local
    coordinates are read from the node tags and ``lat``/``lon`` are rewritten in place.
    """
    import lanelet2

    head = next((h for h in _HEADS[::-1] if payload.startswith(h + _ROOT)), None)
    if head is None or not payload.endswith(b"</osm>"):
        return None
    body = payload[len(head) :]
    inner = body[len(_ROOT) : -len(b"</osm>")]
    centerlines = {}

    def take_centerline(match):
        head, identity, lines, inverted = match.groups()
        members = _CENTERLINE_MEMBER.findall(lines)
        # exactly one centerline member and no other mention of the word in the relation
        if len(members) != 1 or match.group(0).count(b"centerline") != 2:
            raise _Declined
        centerlines[int(identity)] = (int(members[0]), inverted == b"yes")
        return head + lines + b"  </relation>\n"

    try:
        inner = _CENTERLINE.sub(take_centerline, inner)
    except _Declined:
        return None
    # each centerline relation keeps its one role mention; any other mention is not understood
    if inner.count(b"centerline") != len(centerlines) or _OTHER.sub(b"", _NODE.sub(b"", inner)):
        return None
    projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0, 0))
    coordinates = {}

    def rewrite(match):
        point_id, tags, inline = match.group(1), match.group(4), match.group(5)
        found = _NODE_TAG.findall(tags + (inline or b""))
        keys = [key for key, _ in found]
        if any(keys.count(name) != 1 for name in _COORDINATES):
            raise _Declined
        values = dict(found)
        if not all(_NUM_ONLY.fullmatch(values[name]) for name in _COORDINATES):
            raise _Declined
        xyz = tuple(float(values[name]) for name in _COORDINATES)
        coordinates[int(point_id)] = xyz
        gps = _auxiliary_gps(projector, xyz)
        text, start = match.group(0), match.start()
        (lat0, lat1), (lon0, lon1) = (tuple(edge - start for edge in match.span(k)) for k in (2, 3))
        return b"".join(
            (
                text[:lat0],
                repr(gps.lat).encode(),
                text[lat1:lon0],
                repr(gps.lon).encode(),
                text[lon1:],
            )
        )

    try:
        text = _ROOT + _NODE.sub(rewrite, inner) + b"</osm>"
    except _Declined:
        return None
    return text, coordinates, projector, centerlines


def load_osm(payload: bytes) -> LaneletMap:
    """Decode the explicit LOCAL_METERS representation without map loading policy."""
    import lanelet2

    exported = _load_exported(payload)
    if exported is not None:
        text, coordinates, projector, centerlines = exported
        return rebuild(_apply_centerlines(_load_native(text, coordinates, projector), centerlines))

    root = ET.fromstring(payload)
    tags = node_tags(root)
    if any(
        not all(name in values for name in ("local_x", "local_y", "ele"))
        for values in tags.values()
    ):
        raise ValueError("LOCAL_METERS requires local_x/local_y/ele on every OSM node")
    coordinates = {
        id: (float(v["local_x"]), float(v["local_y"]), float(v["ele"])) for id, v in tags.items()
    }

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

    return rebuild(_apply_centerlines(load_local(root, coordinates), centerlines))


def _apply_centerlines(native, centerlines):
    for lane_id, (line_id, inverted) in centerlines.items():
        line = native.lineStringLayer[line_id]
        native.laneletLayer[lane_id].centerline = (
            line.invert() if line.inverted() != inverted else line
        )
    return native


def node_tags(root):
    return {
        int(node.attrib["id"]): {
            tag.attrib["k"]: tag.attrib["v"]
            for tag in node.findall("tag")
            if tag.attrib["k"] in {"local_x", "local_y", "ele"}
        }
        for node in root.findall("node")
    }


def load_local(root, coordinates):
    """Load an OSM tree whose nodes have exact ``{id: (x, y, z)}`` local coordinates.

    Parsing assembles and aligns geometry before point coordinates can be
    restored. Auxiliary GPS therefore represents the actual local geometry.
    """
    import lanelet2

    projector = lanelet2.projection.MercatorProjector(lanelet2.io.Origin(0, 0))
    for node in root.findall("node"):
        gps = _auxiliary_gps(projector, coordinates[int(node.attrib["id"])])
        node.set("lat", repr(gps.lat))
        node.set("lon", repr(gps.lon))
    return _load_native(ET.tostring(root, encoding="utf-8"), coordinates, projector)


def _load_native(text, coordinates, projector):
    import lanelet2

    with TemporaryDirectory(prefix="t4scene-local-osm-") as directory:
        path = Path(directory) / "map.osm"
        path.write_bytes(text)
        native, errors = lanelet2.io.loadRobust(str(path), projector)
    if errors:
        raise ValueError(f"Lanelet2 map could not be loaded completely: {errors[:3]}")
    for point in native.pointLayer:
        point.x, point.y, point.z = coordinates[point.id]
    for lane in native.laneletLayer:
        lane.resetCache()
    return native


def rebuild(native):
    """Rebuild native spatial indices after restoring exact point coordinates."""
    import lanelet2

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
