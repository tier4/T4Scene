"""Explicit, bounded native-map resource registration for Scene exchange."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakSet

from t4scene.data.array_ops import contains_tensor, to_numpy
from t4scene.data.map import MapData, MapReference
from t4scene.protobuf._lanelet import load_autoware_osm, load_osm, osm_bytes

from ._generated import t4_scene_pb2 as pb
from .arrays import read_numeric, write_numeric

if TYPE_CHECKING:
    from lanelet2.core import LaneletMap


def load_autoware_map(osm, projector_info=None) -> MapData:
    """Load an original Autoware Lanelet2 map as it is loaded by Autoware.

    ``osm`` is the OSM file's bytes or path. ``projector_info`` is the mapping read
    from ``map_projector_info.yaml``, with ``projector_type`` MGRS,
    TransverseMercator, UTM, LocalCartesian or Local and, where needed,
    ``map_origin`` with ``latitude``, ``longitude`` and optional ``altitude``.
    With ``Local``, or without projector information, node ``local_x`` and
    ``local_y`` tags give the position; other projectors project ``lat`` and
    ``lon`` and ignore those tags, as Autoware does. Autoware regulatory elements
    are registered and a custom ``centerline`` is kept as parsed.

    The result has ``scope="full"`` and ``has_elevation`` set only if every node has
    ``ele``. It carries no map registration: set ``map_id`` and the origins that
    place the map in your world frame. Pass it to ``MapResourceStore.export_map``
    to produce a resource.
    """
    if isinstance(osm, (str, os.PathLike)):
        with open(osm, "rb") as file:
            osm = file.read()
    native, elevation = load_autoware_osm(bytes(osm), projector_info)
    return MapData(native, scope="full", has_elevation=elevation)


_SCOPE = {"full": pb.MapReference.FULL, "local": pb.MapReference.LOCAL}
_METADATA_ARRAYS = ("global_origin", "global_origin_3d")


def map_to_proto(data: MapReference) -> pb.MapReference:
    """Serialize identity and coordinate metadata supplied by the caller."""
    if contains_tensor(data):
        data = to_numpy(data, detach=True, copy_arrays=False)
    data.validate()
    result = pb.MapReference(
        sha256=data.sha256, scope=_SCOPE[data.scope], has_elevation=data.has_elevation
    )
    if data.map_id is not None:
        result.map_id = data.map_id
    for name in _METADATA_ARRAYS:
        value = getattr(data, name)
        if value is not None:
            write_numeric(result, name, value)
    return result


def map_from_proto(reference: pb.MapReference) -> MapReference:
    """Restore a reference while leaving resource resolution to the caller."""
    if reference.scope not in _SCOPE.values() or not reference.HasField("has_elevation"):
        raise ValueError("map reference requires scope and explicit elevation availability")
    values = {
        field.name: read_numeric(reference, field, value)
        for field, value in reference.ListFields()
        if field.name in _METADATA_ARRAYS
    }
    result = MapReference(
        sha256=reference.sha256,
        map_id=reference.map_id if reference.HasField("map_id") else None,
        scope="full" if reference.scope == pb.MapReference.FULL else "local",
        has_elevation=reference.has_elevation,
        **values,
    )
    result.validate()
    return result


_ENCODINGS = {
    "lanelet2_osm": pb.MapResource.LANELET2_OSM,
    "simple_lanelet2_snapshot": pb.MapResource.SIMPLE_LANELET2_SNAPSHOT,
}
_PREFIXES = {
    pb.MapResource.LANELET2_OSM: b"lanelet2-osm\0local-meters\0",
    pb.MapResource.SIMPLE_LANELET2_SNAPSHOT: b"simple-lanelet2-snapshot\0local-meters\0",
}


def _digest(payload: bytes, encoding=pb.MapResource.LANELET2_OSM) -> str:
    return hashlib.sha256(_PREFIXES[encoding] + payload).hexdigest()


def _verify_resource(resource: pb.MapResource) -> None:
    if resource.encoding not in _PREFIXES:
        raise ValueError("unsupported map resource encoding")
    if resource.projection != pb.MapResource.LOCAL_METERS:
        raise ValueError("unsupported map resource projection")
    if not resource.data or resource.sha256 != _digest(resource.data, resource.encoding):
        raise ValueError("map resource SHA-256 does not match its encoding, data and projection")


def _snapshot_bytes(native):
    # The package's pickle protocol exposes the versioned snapshot as its sole
    # argument. Persist those bytes, without the executable pickle envelope.
    from lanelet2.core import _map_from_snapshot

    restore, args = native.__reduce_ex__(5)
    if restore is not _map_from_snapshot or len(args) != 1 or not isinstance(args[0], bytes):
        raise ValueError("simple-lanelet2 does not expose a supported map snapshot")
    return args[0]


def _load_snapshot(payload):
    from lanelet2.core import _map_from_snapshot

    try:
        return _map_from_snapshot(payload)
    except RuntimeError as error:
        raise ValueError(f"Cannot decode SIMPLE_LANELET2_SNAPSHOT: {error}") from error


class MapResourceStore:
    """Caller-owned cache; register map bytes once, then exchange references.

    Hashes identify exact encoded resources, not semantic geometry equivalence.
    Native maps are immutable after registration. OSM decoding requires support
    for the explicit coordinate profile and the map's regulatory extensions.
    This store performs no network access or path resolution.
    """

    def __init__(self, max_maps: int = 10, *, map_encoding="lanelet2_osm"):
        if isinstance(max_maps, bool) or not isinstance(max_maps, int) or max_maps < 1:
            raise ValueError("max_maps must be a positive integer")
        if map_encoding not in _ENCODINGS:
            raise ValueError(f"map_encoding must be one of {tuple(_ENCODINGS)}")
        self.encoding = _ENCODINGS[map_encoding]
        self.max_maps = max_maps
        self._resources: OrderedDict[str, tuple[LaneletMap, bytes]] = OrderedDict()
        self._keys: WeakKeyDictionary[LaneletMap, dict[str, int]] = WeakKeyDictionary()
        self._aliases: dict[str, WeakSet[LaneletMap]] = {}

    def export_map(self, data: MapData) -> pb.MapResource:
        """Register loaded geometry and return its separately transferable resource."""
        data.validate()
        native = data.lanelet_map
        keys = self._keys.get(native, {})
        for key in reversed(keys):
            if keys[key] == self.encoding:
                resource = self.resource(key)
                keys[key] = keys.pop(key)
                return resource
        payload = (
            osm_bytes(data.lanelet_map)
            if self.encoding == pb.MapResource.LANELET2_OSM
            else _snapshot_bytes(data.lanelet_map)
        )
        key = _digest(payload, self.encoding)
        resource = pb.MapResource(
            sha256=key,
            encoding=self.encoding,
            projection=pb.MapResource.LOCAL_METERS,
            data=payload,
        )
        self._put(data.lanelet_map, resource)
        return resource

    def register(self, resource: pb.MapResource) -> str:
        """Verify and load a received resource; reject corruption before cache lookup."""
        _verify_resource(resource)
        key = resource.sha256
        if key in self._resources:
            self._resources.move_to_end(key)
            return key
        native = (
            load_osm(resource.data)
            if resource.encoding == pb.MapResource.LANELET2_OSM
            else _load_snapshot(resource.data)
        )
        self._put(native, resource)
        return key

    def adopt(self, data: MapData, resource: pb.MapResource) -> str:
        """Bind loaded geometry to its previously exported resource.

        The caller supplies a matching pair. The digest verifies the saved bytes.
        """
        data.validate()
        _verify_resource(resource)
        self._put(data.lanelet_map, resource)
        return resource.sha256

    def _put(self, native, resource):
        key = resource.sha256
        encoded = resource.SerializeToString(deterministic=True)
        self._resources[key] = (native, encoded)
        self._resources.move_to_end(key)
        keys = self._keys.setdefault(native, {})
        keys.pop(key, None)
        keys[key] = resource.encoding
        self._aliases.setdefault(key, WeakSet()).add(native)
        while len(self._resources) > self.max_maps:
            evicted, _ = self._resources.popitem(last=False)
            for alias in self._aliases.pop(evicted):
                bindings = self._keys[alias]
                del bindings[evicted]
                if not bindings:
                    del self._keys[alias]

    def resource(self, key: str) -> pb.MapResource:
        """Return a fresh message for explicit retransmission or persistence."""
        _, encoded = self._get(key)
        return pb.MapResource.FromString(encoded)

    def _get(self, key):
        try:
            value = self._resources[key]
        except KeyError:
            raise KeyError(f"map resource is not registered: {key}") from None
        self._resources.move_to_end(key)
        return value

    def reference(self, data: MapData) -> pb.MapReference:
        """Reference already registered geometry without encoding or loading it."""
        keys = self._keys.get(data.lanelet_map)
        if not keys:
            raise KeyError("map resource is not registered; call export_map first")
        key = next(reversed(keys))
        self._get(key)
        return map_to_proto(MapReference(key, **_registration(data)))

    def resolve(self, reference: pb.MapReference) -> MapData:
        """Share immutable geometry and give each Scene its own registration."""
        native, _ = self._get(reference.sha256)
        data = map_from_proto(reference)
        return MapData(native, **_registration(data))


def _registration(data):
    return dict(
        map_id=data.map_id,
        scope=data.scope,
        has_elevation=data.has_elevation,
        global_origin=data.global_origin,
        global_origin_3d=data.global_origin_3d,
    )
