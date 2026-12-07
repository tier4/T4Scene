"""Optional Autoware integration: original Autoware maps and Autoware regulatory elements.

The generic map and Protobuf modules need Lanelet2 alone. Autoware's regulatory
elements and projectors come from ``autoware_lanelet2_extension_python`` (installed
with ``simple-lanelet2``), imported only here.
"""

from __future__ import annotations

import math
import os
from xml.etree import ElementTree as ET

from t4scene.data.map import MapData
from t4scene.protobuf._lanelet import load_local, node_tags, rebuild

# The extension's TransverseMercatorProjector binding cannot take a scale factor
# and always applies this one.
_BINDING_SCALE_FACTOR = 0.9996


def register_regulatory_elements() -> None:
    """Register Autoware's regulatory elements with Lanelet2 for this process.

    Call it before ``MapResourceStore.register`` on a resource whose map uses
    Autoware rules such as ``detection_area``; stock Lanelet2 rejects their names.
    ``load_autoware_map`` calls it itself. Registration is global and idempotent.
    """
    import autoware_lanelet2_extension_python.regulatory_elements  # noqa: F401


def load_autoware_map(osm, projector_info=None) -> MapData:
    """Load an original Autoware Lanelet2 map the way Autoware's map loader does.

    ``osm`` is the OSM file's bytes or path. ``projector_info`` is the mapping read
    from ``map_projector_info.yaml``. Its ``projector_type`` is one of ``MGRS``,
    ``TransverseMercator``, ``LocalCartesianUTM``, ``LocalCartesian`` or ``Local``.
    The first four project each node's ``lat``/``lon`` and ignore its local tags;
    the last three need ``map_origin`` with ``latitude``, ``longitude`` and an
    optional ``altitude``. ``TransverseMercator`` honours ``scale_factor`` (default
    0.9996). The projected height is the map's Z.

    ``Local`` reads each node's ``local_x``/``local_y`` tags and needs them on every
    node. Omitting ``projector_info`` means ``Local``: T4Scene does not infer MGRS
    from a georeferenced map as Autoware's loader does without a YAML, so pass
    ``projector_info`` for such a map. The loader registers Autoware's regulatory
    elements and keeps a custom ``centerline`` as written.

    The result has ``scope="full"`` and ``has_elevation`` set only if every node has
    ``ele``. It carries no map registration: set ``map_id`` and the origins that
    place the map in your world frame, then pass it to ``MapResourceStore.export_map``.
    """
    import lanelet2

    if isinstance(osm, (str, os.PathLike)):
        with open(osm, "rb") as file:
            osm = file.read()
    info = dict(projector_info or {})
    kind = info.get("projector_type", "Local")
    projector = None
    scale = 1.0
    if kind == "MGRS":
        from autoware_lanelet2_extension_python.projection import MGRSProjector

        projector = MGRSProjector(lanelet2.io.Origin(0, 0))
    elif kind != "Local":
        from autoware_lanelet2_extension_python.projection import TransverseMercatorProjector

        factories = {
            "LocalCartesianUTM": lanelet2.projection.UtmProjector,
            "LocalCartesian": lanelet2.projection.LocalCartesianProjector,
            "TransverseMercator": TransverseMercatorProjector,
        }
        if kind not in factories:
            raise ValueError(f"Unsupported projector_type {kind!r}")
        origin = info.get("map_origin") or {}
        if "latitude" not in origin or "longitude" not in origin:
            raise ValueError(f"projector_type {kind} requires map_origin latitude and longitude")
        # As Autoware's YAML loader: the origin is its latitude and longitude at altitude 0;
        # a map_origin altitude is not used.
        projector = factories[kind](
            lanelet2.io.Origin(float(origin["latitude"]), float(origin["longitude"]), 0.0)
        )
        if kind == "TransverseMercator":
            factor = float(info.get("scale_factor", _BINDING_SCALE_FACTOR))
            if not (math.isfinite(factor) and factor > 0):
                raise ValueError(f"scale_factor must be a positive number, not {factor!r}")
            # Transverse Mercator coordinates are proportional to the scale factor.
            scale = factor / _BINDING_SCALE_FACTOR
    register_regulatory_elements()
    root = ET.fromstring(bytes(osm))
    tags = node_tags(root)
    coordinates = {}
    for node in root.findall("node"):
        values = tags[int(node.attrib["id"])]
        elevation = float(values.get("ele", 0))
        if projector is None:
            if "local_x" not in values or "local_y" not in values:
                message = "A local map needs local_x/local_y on every OSM node"
                if projector_info is None:
                    message += "; projector_info was omitted, so pass it for a georeferenced map"
                raise ValueError(message)
            xyz = float(values["local_x"]), float(values["local_y"]), elevation
        else:
            latitude, longitude = float(node.attrib["lat"]), float(node.attrib["lon"])
            if kind == "MGRS" and not (-80 <= latitude < 84 and -180 <= longitude <= 180):
                # MGRSProjector returns a zero point instead of failing outside UTM.
                raise ValueError("MGRS map requires GPS coordinates in the UTM latitude range")
            point = projector.forward(lanelet2.core.GPSPoint(latitude, longitude, elevation))
            xyz = point.x * scale, point.y * scale, point.z
        coordinates[int(node.attrib["id"])] = xyz
    native = rebuild(load_local(root, coordinates))
    return MapData(
        native,
        scope="full",
        has_elevation=bool(tags) and all("ele" in values for values in tags.values()),
    )
