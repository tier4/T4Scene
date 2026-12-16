"""``load_osm`` decodes the exporter's own text directly and everything else the old way.

The fast path may only take text that is exactly what ``osm_bytes`` writes; for it the native
loader must see the same bytes and return the same map as the ElementTree path does.
"""

import re
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("lanelet2")

from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore, _lanelet


def _plain_road(centerline=False):
    import lanelet2

    core = lanelet2.core

    def point(identity, x, y):
        return core.Point3d(identity, x, y, 3)

    left = core.LineString3d(10, [point(1, 100, 102.25), point(2, 120, 102)])
    right = core.LineString3d(11, [point(3, 100, 98), point(4, 120.125, 98)])
    lane = core.Lanelet(20, left, right, core.AttributeMap({"subtype": "road", "speed": "a b"}))
    if centerline:
        lane.centerline = core.LineString3d(12, [point(5, 100, 100), point(6, 120, 100.5)])
    native = core.LaneletMap()
    native.add(lane)
    native.add(point(40, 108, 100))
    return native


@pytest.fixture
def canonical():
    data = _lanelet.osm_bytes(_plain_road())
    assert _lanelet._load_exported(data) is not None
    return data


def _dump(native):
    layers = (native.pointLayer, native.lineStringLayer, native.laneletLayer)
    return [
        sorted((i.id, tuple(sorted(i.attributes.items()))) for i in layer) for layer in layers
    ] + [sorted((p.id, p.x, p.y, p.z) for p in native.pointLayer)]


def _load(data, *, fast, monkeypatch):
    """The map, or the error, and the bytes the native loader was given."""
    import lanelet2

    seen = []
    real = lanelet2.io.loadRobust

    def spy(path, projector):
        seen.append(open(path, "rb").read())
        return real(path, projector)

    monkeypatch.setattr(lanelet2.io, "loadRobust", spy)
    if not fast:
        monkeypatch.setattr(_lanelet, "_load_exported", lambda payload: None)
    try:
        return _dump(_lanelet.load_osm(data)), seen
    except Exception as error:
        return (type(error), str(error)), seen
    finally:
        monkeypatch.undo()


def _same_as_old(data, monkeypatch):
    new = _load(data, fast=True, monkeypatch=monkeypatch)
    old = _load(data, fast=False, monkeypatch=monkeypatch)
    assert new == old
    return new[0]


def test_exporter_text_takes_the_fast_path_and_matches_the_old_path(canonical, monkeypatch):
    assert _lanelet._load_exported(canonical) is not None
    points = _same_as_old(canonical, monkeypatch)[3]
    assert (1, 100.0, 102.25, 3.0) in points and (4, 120.125, 98.0, 3.0) in points


def test_reexport_is_byte_identical(canonical, monkeypatch):
    new = _lanelet.osm_bytes(_lanelet.load_osm(canonical))
    monkeypatch.setattr(_lanelet, "_load_exported", lambda payload: None)
    assert new == _lanelet.osm_bytes(_lanelet.load_osm(canonical))


def _edit(old, new, count=1):
    return lambda data: data.replace(old, new, count)


NODE = b'<node id="1" visible="true" version="1" lat="'

EDITS = {
    "reordered node attributes": lambda d: re.sub(
        rb'<node id="1" visible="true" version="1" lat="([^"]*)" lon="([^"]*)">',
        rb'<node id="1" version="1" visible="true" lon="\2" lat="\1">',
        d,
        count=1,
    ),
    "lat and lon swapped": lambda d: re.sub(
        rb'(<node id="1" visible="true" version="1") lat="([^"]*)" lon="([^"]*)"',
        rb'\1 lon="\3" lat="\2"',
        d,
        count=1,
    ),
    "duplicate coordinate tag": lambda d: re.sub(
        rb"(<node id=\"1\"[^>]*>\n)", rb'\1    <tag k="ele" v="9.0" />\n', d, count=1
    ),
    "missing ele": lambda d: re.sub(rb'    <tag k="ele" v="3.0" />\n', b"", d, count=1),
    "custom centerline tag": _edit(
        b'<tag k="type" v="lanelet" />',
        b'<tag k="type" v="lanelet" />\n    <tag k="devkit:centerline_inverted" v="no" />',
    ),
    "cdata": _edit(b'<tag k="subtype" v="road" />', b'<tag k="subtype" v="road" /><![CDATA[x]]>'),
    "entity in a value": _edit(b'v="road"', b'v="r&#111;ad"'),
    "entity amp": _edit(b'v="a b"', b'v="a &amp; b"'),
    "tab indent": _edit(b"\n    <tag", b"\n\t<tag"),
    "double space": _edit(b'" />', b'"  />'),
    "no space before slash": _edit(b'" />', b'"/>'),
    "single quotes": _edit(b'<way id="10" visible="true"', b"<way id='10' visible=\"true\""),
    "crlf": lambda d: d.replace(b"\n", b"\r\n"),
    "trailing newline": lambda d: d + b"\n",
    "no declaration": lambda d: d[d.index(b"<osm") :],
    "extra blank lines": lambda d: d.replace(b"?>\n", b"?>\n\n\n", 1),
    "comment": _edit(b"<osm ", b"<!-- c -->\n<osm "),
    "non ascii value": _edit(b'v="a b"', 'v="aéb"'.encode()),
    "non finite coordinate": lambda d: re.sub(rb'(k="local_x" v=")[^"]*', rb"\1nan", d, count=1),
}


@pytest.mark.parametrize("name", sorted(EDITS))
def test_anything_else_falls_back_and_decodes_like_the_old_path(name, canonical, monkeypatch):
    edited = EDITS[name](canonical)
    assert edited != canonical
    assert _lanelet._load_exported(edited) is None
    _same_as_old(edited, monkeypatch)


def _centerlines(native):
    return sorted(
        (lane.id, lane.centerline.id, lane.centerline.inverted(), [p.id for p in lane.centerline])
        for lane in native.laneletLayer
    )


def _inverted_road():
    native = _plain_road(centerline=True)
    lane = native.laneletLayer[20]
    lane.centerline = lane.centerline.invert()
    return native


@pytest.mark.parametrize(
    ("make", "inverted"), [(lambda: _plain_road(centerline=True), "no"), (_inverted_road, "yes")]
)
def test_a_custom_centerline_export_is_taken_and_identical(make, inverted, monkeypatch):
    data = _lanelet.osm_bytes(make())
    assert f'<tag k="devkit:centerline_inverted" v="{inverted}" /></relation>'.encode() in data
    assert _lanelet._load_exported(data) is not None
    _same_as_old(data, monkeypatch)
    new = _lanelet.load_osm(data)
    monkeypatch.setattr(_lanelet, "_load_exported", lambda payload: None)
    old = _lanelet.load_osm(data)
    assert _centerlines(new) == _centerlines(old)
    lane = new.laneletLayer[20]
    assert lane.centerline.id == 12
    assert [p.id for p in lane.centerline] == ([6, 5] if inverted == "yes" else [5, 6])


def _centerline_data():
    return _lanelet.osm_bytes(_plain_road(centerline=True))


CENTERLINE_EDITS = {
    "tag on its own line": lambda d: d.replace(
        b'  <tag k="devkit:centerline_inverted" v="no" /></relation>',
        b'    <tag k="devkit:centerline_inverted" v="no" />\n  </relation>',
    ),
    "direction not yes or no": _edit(
        b'devkit:centerline_inverted" v="no"', b'devkit:centerline_inverted" v="maybe"'
    ),
    "direction tag without member": _edit(b'role="centerline"', b'role="other"'),
    "centerline member without tag": lambda d: d.replace(
        b'  <tag k="devkit:centerline_inverted" v="no" /></relation>', b"  </relation>"
    ),
    "second centerline member": _edit(
        b'role="centerline" />\n',
        b'role="centerline" />\n    <member type="way" ref="12" role="centerline" />\n',
    ),
    "centerline member that is not a way": _edit(
        b'type="way" ref="12" role="centerline"', b'type="node" ref="12" role="centerline"'
    ),
    "centerline in a plain tag": _edit(
        b'<tag k="subtype" v="road" />', b'<tag k="subtype" v="centerline" />'
    ),
    "duplicate direction tag": _edit(
        b'  <tag k="devkit:centerline_inverted" v="no" />',
        b'  <tag k="devkit:centerline_inverted" v="no" /><tag k="devkit:centerline_inverted" v="no" />',
    ),
}


@pytest.mark.parametrize("name", sorted(CENTERLINE_EDITS))
def test_centerline_text_it_does_not_fully_understand_falls_back(name, monkeypatch):
    edited = CENTERLINE_EDITS[name](_centerline_data())
    assert edited != _centerline_data()
    assert _lanelet._load_exported(edited) is None
    _same_as_old(edited, monkeypatch)


def _layout_a(data):
    """The other layout the exporter writes: every node tag on its own line."""
    return re.sub(
        rb'\n  (<tag k="local_x"[^>]*/>)(<tag k="local_y"[^>]*/>)</node>',
        rb"\n    \1\n    \2\n  </node>",
        data,
    )


@pytest.mark.parametrize(
    "tags",
    [
        b'    <tag k="color" v="yellow" />\n    <tag k="type" v="begin" />\n',
        b'    <tag k="arrow" v="x" />\n',
    ],
)
def test_nodes_with_other_tags_are_taken_and_identical(tags, canonical, monkeypatch):
    edited = re.sub(rb'(<node id="1"[^>]*>\n)', rb"\1" + tags, canonical, 1)
    assert edited != canonical and _lanelet._load_exported(edited) is not None
    result = _same_as_old(edited, monkeypatch)
    assert dict(result[0])[1] != ()  # the extra tags reach the native point


def _ele_inline(data):
    """The third layout: a node that lacked ``ele`` gets it appended after its last line."""
    return re.sub(
        rb'(<node id="1"[^>]*>\n)    <tag k="ele" v="3.0" />\n(.*?)  </node>',
        rb'\1\2  <tag k="ele" v="3.0" /></node>',
        data,
        count=1,
        flags=re.S,
    )


def _swapped_inline(data):
    return re.sub(rb'(<tag k="local_x"[^>]*/>)(<tag k="local_y"[^>]*/>)', rb"\2\1", data, count=1)


@pytest.mark.parametrize(
    "variant", [lambda d: _ele_inline(_layout_a(d)), _swapped_inline, _layout_a]
)
def test_other_exporter_layouts_are_taken_and_identical(variant, canonical, monkeypatch):
    edited = variant(canonical)
    assert edited != canonical and _lanelet._load_exported(edited) is not None
    assert _same_as_old(edited, monkeypatch) == _same_as_old(canonical, monkeypatch)


def test_both_node_layouts_are_taken_and_identical(canonical, monkeypatch):
    other = _layout_a(canonical)
    assert other != canonical and _lanelet._load_exported(other) is not None
    assert _same_as_old(other, monkeypatch) == _same_as_old(canonical, monkeypatch)


MALFORMED = {
    "empty": b"",
    "not xml": b"hello",
    "truncated": None,
    "missing local_x": None,
    "bad centerline direction": None,
    "unknown node": None,
    "huge coordinate": None,
    "way closed as a relation": None,
    "way not closed": None,
    "extra way end": None,
}


@pytest.mark.parametrize("name", sorted(MALFORMED))
def test_malformed_input_raises_what_the_old_path_raises(name, canonical, monkeypatch):
    if name == "truncated":
        data = canonical[: len(canonical) // 2]
    elif name == "missing local_x":
        data = re.sub(rb'<tag k="local_x"[^>]*/>', b"", canonical, count=1)
    elif name == "bad centerline direction":
        data = canonical.replace(
            b'<tag k="type" v="lanelet" />',
            b'<tag k="type" v="lanelet" />\n    <tag k="devkit:centerline_inverted" v="maybe" />',
        )
    elif name == "unknown node":
        data = canonical.replace(b'<nd ref="1"', b'<nd ref="99999"')
    elif name == "way closed as a relation":
        data = canonical.replace(b"  </way>\n", b"  </relation>\n", 1)
    elif name == "way not closed":
        data = canonical.replace(b"  </way>\n", b"", 1)
    elif name == "extra way end":
        data = canonical.replace(b"  </way>\n", b"  </way>\n  </way>\n", 1)
    elif name == "huge coordinate":
        data = re.sub(rb'(k="local_y" v=")[^"]*', rb"\g<1>1e300", canonical, count=1)
    else:
        data = MALFORMED[name]
    new = _load(data, fast=True, monkeypatch=monkeypatch)[0]
    old = _load(data, fast=False, monkeypatch=monkeypatch)[0]
    assert new == old
    assert isinstance(new[0], type) and issubclass(new[0], Exception), "must raise"
    if name in {"way closed as a relation", "way not closed", "extra way end"}:
        assert new[0] is ET.ParseError


def test_store_round_trip_uses_the_fast_decoder(monkeypatch):
    road = MapData(_plain_road(), scope="full", has_elevation=True)
    resource = MapResourceStore().export_map(road)
    assert _lanelet._load_exported(resource.data) is not None
    receiver = MapResourceStore()
    receiver.register(resource)
