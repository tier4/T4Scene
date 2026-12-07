"""Using a shared native map in a Scene and transferring its resource once."""

import hashlib
import sys
from xml.etree import ElementTree

import numpy as np
import pytest

from t4scene import SceneMetadata, T4Scene
from t4scene.data.map import MapData, MapReference
from t4scene.protobuf import MapResourceStore


@pytest.mark.parametrize("encoding", ["lanelet2_osm", "simple_lanelet2_snapshot"])
def test_loaded_map_shared_by_frames_and_restored_from_resource(encoding, native_road):
    native = native_road
    scene = T4Scene(
        SceneMetadata("road"),
        np.array([10, 20]),
        0,
        map=MapData(native, has_elevation=True, map_id="town", scope="local"),
    )
    assert scene.frame_at(1).map.lanelet_map is native
    assert scene.slice_time(0, 1).map.lanelet_map is native

    sender = MapResourceStore(map_encoding=encoding)
    with pytest.raises(KeyError):
        scene.to_proto(map_resources=sender)
    resource = sender.export_map(scene.map)
    message = scene.to_proto(map_resources=sender)
    reference = T4Scene.from_proto(message).map
    assert isinstance(reference, MapReference) and reference.sha256 == resource.sha256

    receiver = MapResourceStore()
    with pytest.raises(KeyError):
        T4Scene.from_proto(message, map_resources=receiver)
    receiver.register(resource)
    restored = T4Scene.from_proto(message, map_resources=receiver)
    assert (restored.map.map_id, restored.map.scope) == ("town", "local")
    lane = restored.current_frame.map.lanelet_map.laneletLayer[20]
    assert [reg.id for reg in lane.regulatoryElements] == [30]
    assert [point.id for point in lane.centerline] == [5, 6]
    assert (
        T4Scene.from_proto(message, map_resources=receiver).map.lanelet_map
        is restored.map.lanelet_map
    )
    original = T4Scene.from_proto(message, map_resources=receiver).map
    restored.map.map_id = "edited"
    assert original.map_id == "town" and original.lanelet_map is restored.map.lanelet_map
    resource.data += b"x"
    with pytest.raises(ValueError, match="SHA-256"):
        receiver.register(resource)


def test_osm_custom_centerline_requires_direction(native_road):
    road = MapData(native_road, scope="full", has_elevation=True)
    resource = MapResourceStore().export_map(road)
    osm = ElementTree.fromstring(resource.data)
    relation = osm.find("relation[@id='20']")
    assert relation is not None
    direction = relation.find("tag[@k='devkit:centerline_inverted']")
    assert direction is not None
    relation.remove(direction)
    resource.data = ElementTree.tostring(osm)
    resource.sha256 = hashlib.sha256(b"lanelet2-osm\0local-meters\0" + resource.data).hexdigest()

    with pytest.raises(ValueError, match="custom centerline requires direction"):
        MapResourceStore().register(resource)


@pytest.mark.parametrize("encoding", ["lanelet2_osm", "simple_lanelet2_snapshot"])
def test_adopt_saved_map_without_transcoding(native_road, encoding, monkeypatch):
    from t4scene.protobuf import maps

    scene = T4Scene(
        SceneMetadata("road"),
        np.array([10]),
        0,
        map=MapData(native_road, scope="full", has_elevation=True),
    )
    resource = MapResourceStore(map_encoding=encoding).export_map(scene.map)
    for operation in ("osm_bytes", "load_osm", "_snapshot_bytes", "_load_snapshot"):
        monkeypatch.setattr(maps, operation, lambda *_: pytest.fail("transcoded an adopted map"))
    store = MapResourceStore(map_encoding=encoding)
    key = store.adopt(scene.map, resource)
    assert key == resource.sha256
    assert store.export_map(scene.map) == resource
    message = scene.to_proto(map_resources=store)
    assert message.map.sha256 == key
    assert T4Scene.from_proto(message, map_resources=store).map.lanelet_map is native_road
    resource.data += b"x"
    with pytest.raises(ValueError, match="SHA-256"):
        store.adopt(scene.map, resource)
    assert store.resource(key).data != resource.data


def test_export_after_other_encoding_is_adopted(native_road, monkeypatch):
    from t4scene.protobuf import maps

    road = MapData(native_road, scope="full", has_elevation=True)
    store = MapResourceStore()
    osm = store.export_map(road)
    snapshot = MapResourceStore(map_encoding="simple_lanelet2_snapshot").export_map(road)
    store.adopt(road, snapshot)
    assert store.reference(road).sha256 == snapshot.sha256
    monkeypatch.setattr(maps, "osm_bytes", lambda *_: pytest.fail("redundant encoding"))
    assert store.export_map(road) == osm
    assert store.reference(road).sha256 == osm.sha256


def test_read_refreshes_cache_without_changing_preferred_encoding(native_road):
    from lanelet2.core import LaneletMap, Point3d

    store = MapResourceStore(max_maps=2)
    road = MapData(native_road, scope="full", has_elevation=True)
    osm = store.export_map(road)
    ref = store.reference(road)
    snapshot = MapResourceStore(map_encoding="simple_lanelet2_snapshot").export_map(road)
    store.adopt(road, snapshot)
    store.resolve(ref)
    extra = LaneletMap()
    extra.add(Point3d(70, 5, 6, 0))
    store.export_map(MapData(extra, scope="local", has_elevation=False))
    assert store.reference(road).sha256 == osm.sha256
    with pytest.raises(KeyError):
        store.resource(snapshot.sha256)


def test_default_store_holds_ten_resources():
    from lanelet2.core import LaneletMap, Point3d

    store = MapResourceStore()
    keys = []
    for i in range(1, 12):
        native = LaneletMap()
        native.add(Point3d(i, i, 0, 0))
        keys.append(store.export_map(MapData(native, scope="local", has_elevation=False)).sha256)
    with pytest.raises(KeyError):
        store.resource(keys[0])
    assert [store.resource(key).sha256 for key in keys[1:]] == keys[1:]


def test_equal_resources_keep_both_native_maps_registered():
    from lanelet2.core import LaneletMap, Point3d

    store = MapResourceStore(max_maps=1)
    maps = []
    for _ in range(2):
        native = LaneletMap()
        native.add(Point3d(1, 10.0, 20.0, 30.0))
        maps.append(MapData(native, scope="full", has_elevation=True))
    first, second = (store.export_map(road) for road in maps)
    assert first == second
    for road in maps:
        assert store.reference(road).sha256 == first.sha256

    replacement = LaneletMap()
    replacement.add(Point3d(2, 10.0, 20.0, 30.0))
    store.export_map(MapData(replacement, scope="full", has_elevation=True))
    for road in maps:
        with pytest.raises(KeyError):
            store.reference(road)


def test_standard_resource_round_trips_without_the_autoware_extension(native_road, monkeypatch):
    monkeypatch.setitem(sys.modules, "autoware_lanelet2_extension_python", None)
    resource = MapResourceStore().export_map(MapData(native_road, scope="full", has_elevation=True))
    receiver = MapResourceStore()
    receiver.register(resource)
    lane = receiver._get(resource.sha256)[0].laneletLayer[20]
    assert [reg.id for reg in lane.regulatoryElements] == [30]
    assert [point.id for point in lane.centerline] == [5, 6]
