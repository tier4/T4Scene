# Use a Lanelet2 map with a Python Scene

A Scene can share one static map across all its frames. At a given frame, the
route names lane IDs and traffic light observations name regulatory element IDs.
The Lanelet2 map connects those two sets of IDs. Install the `maps` extra to
work with loaded geometry. See the [Python installation guide](README.md#install-the-sdk).

## Attach geometry and locate it in Scene coordinates

The following steps use an existing `scene` and a `native_map` loaded by your
application (`lanelet2.core.LaneletMap` from `simple-lanelet2`). In this
example both map and Scene coordinates are already world coordinates, and the
map contains measured elevations. Supply the actual registrations and elevation
flag for your data.

```python
import numpy as np
from t4scene.data.map import MapData, map_to_scene

scene.map = MapData(native_map, scope="full", has_elevation=True, global_origin_3d=np.eye(4))
scene.global_origin_3d = np.eye(4)
local = scene.reanchor((10.0, 20.0, 0.0))
point_in_map = np.array([11.0, 22.0, 0.0, 1.0])
print(map_to_scene(local) @ point_in_map)  # [1. 2. 0. 1.]
```

`map_to_scene` requires `global_origin_3d` on the Scene or frame and a
map-to-world registration. It uses the map's `global_origin_3d` when present
and its planar `global_origin=(x, y, yaw)` otherwise. Here x and y locate the
map origin in world metres and yaw is its rotation in radians.

On CPU and CUDA, the relative transform uses float32 when both registrations
are floating point with 32 bits or fewer. Other registrations on these devices
yield at least float64. For Torch points of a different dtype,
use `transform @ point.to(transform)` with `transform = map_to_scene(scene)`.

A `MapReference` supplies enough map metadata for this transform. Geometric
queries require the loaded map. Frames, slices and reanchored Scenes share that
geometry, so treat it as read-only.

## Follow a route to the observed lights

Continue with the Scene above. This visits the first route segment's candidate
lanes and prints the raw element colors for each matching observation. A group
may contain several elements, for example a circle and a turn arrow.

```python
from t4scene.data.map import traffic_light_group_ids

frame = scene.current_frame
lights = frame.traffic_lights
if frame.route is not None and frame.route.segments and lights is not None:
    for lane_id in frame.route.segments[0].lane_ids:
        groups = traffic_light_group_ids(frame.map, int(lane_id))
        for row, group_id in enumerate(lights.group_ids):
            if int(group_id) in groups:
                start, stop = map(int, lights.element_offsets[row : row + 2])
                print(lane_id, group_id, lights.element_colors[start:stop])
```

An empty list from `traffic_light_group_ids` means the lane has no attached
traffic light. A mapped group can also be absent from this particular
observation. Cache the lane-to-group IDs when you reuse the same immutable map,
and select the observations separately for each frame.

## Load an Autoware Lanelet2 map

The generic map and Protobuf modules need Lanelet2 alone: a caller with a native
`LaneletMap` passes it to `MapResourceStore.export_map` and registers the resource
without Autoware. The optional `t4scene.autoware` module adds what an original
Autoware map needs. `load_autoware_map` turns `lanelet2_map.osm` with its
`map_projector_info.yaml` into `MapData`. Pass the file's path or bytes and the
projector information as a mapping.

```python
import yaml
from t4scene.autoware import load_autoware_map
from t4scene.protobuf import MapResourceStore

with open("map_projector_info.yaml") as file:
    info = yaml.safe_load(file)
data = load_autoware_map("lanelet2_map.osm", info)
data.map_id = "my-map"  # the loader sets no registration
resource = MapResourceStore().export_map(data)
```

The loader follows Autoware's map loader, with the YAML's own names for
`projector_type`. With `Local` a node's `local_x` and `local_y` tags are its
position and every node needs them. With `MGRS`, `TransverseMercator`,
`LocalCartesianUTM` or `LocalCartesian` the node is projected from `lat` and `lon`
and the local tags are ignored (the last three need `map_origin`). MGRS gives the
easting and northing within the 100 km grid cell. `TransverseMercator` honours
`scale_factor`, default 0.9996. The projected height is the Z coordinate, so a
`LocalCartesian` map's Z is its height in the local tangent frame, not the `ele`
tag. A custom `centerline` is kept as written. `has_elevation` is true only when
every node has `ele`. The result is `scope="full"` with no origin: set `map_id`,
`global_origin` or `global_origin_3d` to place it in your world frame.

Omitting `projector_info` means `Local`. T4Scene does not infer MGRS from a
georeferenced map as Autoware's loader does when no YAML exists, so a map without
local tags raises an error asking for `projector_info`. Pass it for georeferenced
maps.

Autoware's regulatory elements (such as `detection_area`) are registered with
Lanelet2 by `load_autoware_map`. A process that only receives a resource using such
rules calls `t4scene.autoware.register_regulatory_elements()` before
`MapResourceStore.register`; without it, stock Lanelet2 rejects the rule names. Both
functions need the `maps` extra. For a complete example, see
[the loader tests](tests/test_autoware_map.py).

## Exchange a map once

Export the loaded map once in the sending process. Transfer the returned
`MapResource` to the receiver, followed by any Scenes that reference it.
The messages below can be serialized separately with `SerializeToString()`.

```python
from t4scene import T4Scene
from t4scene.protobuf import MapResourceStore

sender = MapResourceStore()
resource = sender.export_map(scene.map)
message = scene.to_proto(map_resources=sender)

receiver = MapResourceStore()
receiver.register(resource)
restored = T4Scene.from_proto(message, map_resources=receiver)
lanelet_map = restored.map.lanelet_map
```

Keep each store alive across windows. Decoding a Scene without the store
returns a map reference with its SHA-256 and registration. To exchange with
C++, use the default `lanelet2_osm` encoding. For Python workers using
compatible `simple-lanelet2` versions, select
`MapResourceStore(map_encoding="simple_lanelet2_snapshot")` on the sender.

A map of standard Lanelet2 primitives reads with Lanelet2 alone. A map using
Autoware-specific rules (such as `detection_area`) needs them registered first with
`t4scene.autoware.register_regulatory_elements()`; with the ROS2 Humble Lanelet2
bindings that requires the matching `autoware_lanelet2_extension_python` from the
sourced workspace, and `simple-lanelet2` bundles the extension for its own bindings.

If a new worker already has the loaded geometry **and** the resource previously
exported from that geometry, call `store.adopt(scene.map, saved_resource)`.
The store checks the encoding, projection and digest and reuses the loaded
object. The caller identifies the matching pair. Choose the saved encoding
when re-exporting. For complete examples, see [resource reuse](tests/test_native_maps.py)
and the [Python/C++ round trip](../tests/test_map_exchange.py).

By default the store holds ten distinct encoded resources. Reading a resource
refreshes its eviction priority. Exporting a previously registered encoding
reuses its bytes and selects it for subsequent Scene references. Adopting a
resource binds its hash to the supplied native map.
