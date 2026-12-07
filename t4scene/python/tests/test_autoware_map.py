"""Loading an original Autoware Lanelet2 map into a MapResource."""

import math

import pytest

pytest.importorskip("lanelet2")

import lanelet2  # noqa: E402

from t4scene.autoware import load_autoware_map, register_regulatory_elements  # noqa: E402
from t4scene.protobuf import MapResourceStore  # noqa: E402

LAT, LON = 35.6491, 139.753
# id -> (x east, y north) of a short two-way lane, in metres from (LAT, LON)
NODES = {1: (0, 1), 2: (10, 1), 3: (0, -1), 4: (10, -1), 5: (0, 0.1), 6: (5, 0.2), 7: (10, 0.1)}
# the detection area's polygon, beside the lane
AREA = {40: (2, 3), 41: (4, 3), 42: (3, 4)}


def _gps(x, y):
    projector = lanelet2.projection.UtmProjector(lanelet2.io.Origin(LAT, LON), False, False)
    origin = projector.forward(lanelet2.core.GPSPoint(LAT, LON, 0))
    return projector.reverse(lanelet2.core.BasicPoint3d(origin.x + x, origin.y + y, 0))


def _osm(local=None, elevation=True, centerline=True, regulatory=False):
    """An Autoware-style OSM. ``local`` adds local_x/local_y tags (x + 1000, y + 2000)."""
    lines = ['<?xml version="1.0"?>', '<osm version="0.6" generator="test">']
    for id, (x, y) in {**NODES, **(AREA if regulatory else {})}.items():
        gps = _gps(x, y)
        tags = ""
        if local and (local is True or id in local):
            tags += f'<tag k="local_x" v="{x + 1000}"/><tag k="local_y" v="{y + 2000}"/>'
        if elevation:
            tags += f'<tag k="ele" v="{3 + id}"/>'
        lines.append(f'<node id="{id}" lat="{gps.lat!r}" lon="{gps.lon!r}">{tags}</node>')
    ways = {10: (1, 2), 11: (3, 4), 12: (5, 6, 7)}
    for id, refs in ways.items():
        refs = "".join(f'<nd ref="{r}"/>' for r in refs)
        lines.append(f'<way id="{id}">{refs}<tag k="type" v="line_thin"/></way>')
    if regulatory:
        refs = "".join(f'<nd ref="{r}"/>' for r in (*AREA, next(iter(AREA))))
        lines.append(
            f'<way id="13">{refs}<tag k="type" v="detection_area"/><tag k="area" v="yes"/></way>'
        )
    members = '<member type="way" ref="10" role="left"/><member type="way" ref="11" role="right"/>'
    if centerline:
        members += '<member type="way" ref="12" role="centerline"/>'
    if regulatory:
        members += '<member type="relation" ref="30" role="regulatory_element"/>'
    lines.append(
        f'<relation id="20">{members}<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
        '<tag k="location" v="urban"/><tag k="one_way" v="yes"/></relation>'
    )
    if regulatory:
        lines.append(
            '<relation id="30"><member type="way" ref="12" role="ref_line"/>'
            '<member type="way" ref="13" role="refers"/>'
            '<tag k="type" v="regulatory_element"/><tag k="subtype" v="detection_area"/></relation>'
        )
    lines.append("</osm>")
    return "\n".join(lines).encode()


def _one_node(lat, lon, ele=0):
    return (
        f'<osm version="0.6"><node id="1" lat="{lat}" lon="{lon}"><tag k="ele" v="{ele}"/></node></osm>'
    ).encode()


def _points(data):
    return {p.id: (p.x, p.y, p.z) for p in data.lanelet_map.pointLayer}


def test_local_tags_without_projector_info():
    data = load_autoware_map(_osm(local=True))
    assert data.scope == "full" and data.has_elevation is True
    assert _points(data)[2] == (1010.0, 2001.0, 5.0)
    lane = data.lanelet_map.laneletLayer[20]
    assert [p.id for p in lane.leftBound] == [1, 2]
    assert [p.id for p in lane.rightBound] == [3, 4]


def test_missing_local_tags_without_projector_info_is_rejected():
    with pytest.raises(ValueError, match="local_x/local_y"):
        load_autoware_map(_osm(local={1, 2}))
    with pytest.raises(ValueError, match="local_x/local_y"):
        load_autoware_map(_osm(), {"projector_type": "Local"})
    with pytest.raises(ValueError, match="Unsupported"):
        load_autoware_map(_osm(), {"projector_type": "Nope"})
    with pytest.raises(ValueError, match="Unsupported"):
        load_autoware_map(_osm(), {"projector_type": "UTM"})
    with pytest.raises(ValueError, match="map_origin"):
        load_autoware_map(_osm(), {"projector_type": "TransverseMercator"})


def test_omitting_projector_info_means_local_and_says_so_for_georeferenced_maps():
    with pytest.raises(ValueError, match="so pass it for a georeferenced map"):
        load_autoware_map(_osm())
    with pytest.raises(ValueError) as error:
        load_autoware_map(_osm(), {"projector_type": "Local"})
    assert "local_x/local_y" in str(error.value) and "omitted" not in str(error.value)


def test_mgrs_uses_utm_coordinates_within_the_grid_cell():
    data = load_autoware_map(_osm(), {"projector_type": "MGRS", "mgrs_grid": "54SUE"})
    projector = lanelet2.projection.UtmProjector(lanelet2.io.Origin(LAT, LON), False, False)
    for id, (x, y) in NODES.items():
        gps = _gps(x, y)
        expected = projector.forward(lanelet2.core.GPSPoint(gps.lat, gps.lon, 0))
        px, py, pz = _points(data)[id]
        assert (px, py) == (expected.x % 100_000, expected.y % 100_000)
        assert pz == 3 + id
    assert abs(_points(data)[2][0] - _points(data)[1][0] - 10) < 1e-3


def test_projected_maps_ignore_local_tags():
    for kind in ("MGRS", "Local"):
        info = {"projector_type": kind}
        if kind == "Local":
            assert _points(load_autoware_map(_osm(local=True), info))[1][:2] == (1000.0, 2001.0)
            continue
        points = _points(load_autoware_map(_osm(local=True), info))
        assert points == _points(load_autoware_map(_osm(), info))
        assert points[2][0] < 100_000


def test_transverse_mercator_about_the_map_origin():
    origin = {"latitude": LAT, "longitude": LON, "altitude": 0}
    info = {"projector_type": "TransverseMercator", "map_origin": origin}
    points = _points(load_autoware_map(_osm(), info))
    from autoware_lanelet2_extension_python.projection import TransverseMercatorProjector

    projector = TransverseMercatorProjector(lanelet2.io.Origin(LAT, LON, 0))
    for id, (x, y) in NODES.items():
        gps = _gps(x, y)
        expected = projector.forward(lanelet2.core.GPSPoint(gps.lat, gps.lon, 0))
        assert points[id][:2] == (expected.x, expected.y)
    assert points[1][:2] == pytest.approx((0, 1), abs=0.2)


def _meridian_arc(lat0, lat1):
    """Distance along a WGS84 meridian, by integrating the meridian radius of curvature."""
    from scipy.integrate import quad

    a, e2 = 6378137.0, 0.00669437999014

    def radius(phi):
        return a * (1 - e2) / (1 - e2 * math.sin(phi) ** 2) ** 1.5

    return quad(radius, math.radians(lat0), math.radians(lat1), epsabs=1e-9)[0]


@pytest.mark.parametrize(
    ("factor", "northing"), [(None, 11089.711), (0.9996, 11089.711), (0.9999, 11093.040)]
)
def test_transverse_mercator_applies_scale_factor(factor, northing):
    # On the central meridian the northing is the scale factor times the arc length.
    node = (35.1, 139.0)
    info = {
        "projector_type": "TransverseMercator",
        "map_origin": {"latitude": 35, "longitude": 139},
    }
    if factor is not None:
        info["scale_factor"] = factor
    x, y, _ = _points(load_autoware_map(_one_node(*node), info))[1]
    assert (x, y) == pytest.approx((0, northing), abs=2e-3)
    assert y == pytest.approx((factor or 0.9996) * _meridian_arc(35, 35.1), abs=2e-3)


def test_transverse_mercator_rejects_a_non_positive_scale_factor():
    info = {
        "projector_type": "TransverseMercator",
        "map_origin": {"latitude": 35, "longitude": 139},
    }
    for factor in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="scale_factor"):
            load_autoware_map(_one_node(35.1, 139.0), {**info, "scale_factor": factor})


def test_local_cartesian_keeps_the_projected_height_like_lanelet2():
    origin = lanelet2.io.Origin(35, 139, 0)
    osm = _one_node(35.1, 139.0, ele=55)
    info = {"projector_type": "LocalCartesian", "map_origin": {"latitude": 35, "longitude": 139}}
    point = _points(load_autoware_map(osm, info))[1]
    projector = lanelet2.projection.LocalCartesianProjector(origin)
    expected = projector.forward(lanelet2.core.GPSPoint(35.1, 139.0, 55))
    assert point == pytest.approx((expected.x, expected.y, expected.z), abs=1e-6)
    assert point[2] == pytest.approx(45.32, abs=0.01)


def test_the_yaml_origin_is_at_altitude_zero_as_in_autoware():
    osm = _one_node(35.0, 139.0, ele=55)
    origin = {"latitude": 35, "longitude": 139, "altitude": 40}
    info = {"projector_type": "LocalCartesian", "map_origin": origin}
    assert _points(load_autoware_map(osm, info))[1][2] == pytest.approx(55.0, abs=1e-6)


def test_utm_projectors_are_selected_by_autoware_names():
    origin = {"latitude": LAT, "longitude": LON}
    cartesian = _points(
        load_autoware_map(_osm(), {"projector_type": "LocalCartesian", "map_origin": origin})
    )
    assert cartesian[4][0] - cartesian[3][0] == pytest.approx(10, abs=0.01)
    utm = _points(
        load_autoware_map(_osm(), {"projector_type": "LocalCartesianUTM", "map_origin": origin})
    )
    assert utm[4][0] - utm[3][0] == pytest.approx(10, abs=0.01)
    assert utm[3] != cartesian[3]


def test_elevation_requires_every_node():
    assert load_autoware_map(_osm(local=True, elevation=False)).has_elevation is False
    flat = load_autoware_map(_osm(local=True, elevation=False))
    assert {z for _, _, z in _points(flat).values()} == {0.0}
    assert load_autoware_map(_osm(local=True)).has_elevation is True


def test_custom_centerline_needs_no_sdk_direction_tag():
    lane = load_autoware_map(_osm(local=True)).lanelet_map.laneletLayer[20]
    assert [p.id for p in lane.centerline] == [5, 6, 7]
    plain = load_autoware_map(_osm(local=True, centerline=False)).lanelet_map.laneletLayer[20]
    assert [p.id for p in plain.centerline] != [5, 6, 7]  # derived from the bounds


def test_autoware_regulatory_element_loads_and_exports():
    data = load_autoware_map(_osm(local=True, regulatory=True))
    lane = data.lanelet_map.laneletLayer[20]
    assert [(reg.id, reg.attributes["subtype"]) for reg in lane.regulatoryElements] == [
        (30, "detection_area")
    ]


def test_path_and_bytes_give_the_same_resource(tmp_path):
    path = tmp_path / "lanelet2_map.osm"
    path.write_bytes(_osm(local=True, regulatory=True))
    first = MapResourceStore().export_map(load_autoware_map(path))
    second = MapResourceStore().export_map(load_autoware_map(path.read_bytes()))
    assert first.sha256 == second.sha256
    receiver = MapResourceStore()
    register_regulatory_elements()
    receiver.register(first)  # decodes the exported OSM with the SDK's own reader
    native = receiver._get(first.sha256)[0]
    assert [p.id for p in native.laneletLayer[20].centerline] == [5, 6, 7]
    assert (native.pointLayer[2].x, native.pointLayer[2].z) == (1010.0, 5.0)
    (rule,) = native.laneletLayer[20].regulatoryElements
    assert (rule.id, rule.attributes["subtype"]) == (30, "detection_area")
    members = {entry.key(): [p.id for p in entry.data()] for entry in rule.parameters}
    assert members == {"refers": [13], "ref_line": [12]}  # the area's geometry survives
