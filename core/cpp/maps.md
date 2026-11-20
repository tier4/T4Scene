# Use a Lanelet2 map with a C++ Scene

One Scene holds one static map for the whole time window. Frames and time
slices share a `std::shared_ptr<const lanelet::LaneletMap>`. A route segment
contains candidate lane IDs. Observed lights use the regulatory element IDs
attached to the lanes.

For resource exchange, [install the SDK](README.md#install-the-sdk) with
`-DT4SCENE_WITH_MAPS=ON` and link your application to
`t4scene::protobuf_maps`. For an in-memory lane query you can link
`t4scene::data` and Lanelet2 core directly. Coordinate transforms alone only
require `t4scene::data`.

## Attach geometry and register its coordinates

This function attaches an already loaded map to a Scene. Supply the actual
map-to-world and Scene-to-world transforms as row-major rigid 4×4 matrices.
The example assumes a full map with measured elevations.

```cpp
#include <t4_scene/scene.hpp>
#include <t4_scene/lanelet_map.hpp>

void attach_map(t4::scene::T4Scene &scene,
                std::shared_ptr<const lanelet::LaneletMap> native_map,
                const t4::scene::Transform3D &map_to_world,
                const t4::scene::Transform3D &scene_to_world) {
  auto &map = scene.map.emplace();
  map.lanelet_map = native_map;
  map.scope = t4::scene::MapScope::Full;
  map.has_elevation = true;
  map.global_origin_3d = map_to_world;
  scene.global_origin_3d = scene_to_world;
}
```

Use `t4::scene::map_to_scene(scene)` or pass `scene.current_frame()` to get
the transform from map coordinates into Scene axes. It acts on homogeneous
column vectors and needs only the two registrations. For example, if both
registrations are identity and you reanchor the Scene at `{10, 20, 0}` (metres,
metres, radians), the map point `(11, 22, 0)` is at `(1, 2, 0)` in the new Scene.

## Read the lights controlling a route lane

Given a frame with loaded geometry, this visits the first route segment's
candidate lanes and prints the IDs of mapped lights observed in that frame.

```cpp
#include <algorithm>
#include <iostream>
#include <t4_scene/lanelet_map.hpp>

void print_route_lights(const t4::scene::T4Frame &frame) {
  if (!frame.map || !frame.map->lanelet_map || !frame.route ||
      frame.route->segments.empty() || !frame.traffic_lights)
    return;
  const auto &lights = *frame.traffic_lights;
  if (!lights.group_ids) return;
  for (auto lane : frame.route->segments.front().lane_ids) {
    const auto ids = t4::scene::traffic_light_group_ids(*frame.map, lane);
    for (std::size_t row = 0; row < lights.group_ids->size(); ++row) {
      const auto group = lights.group_ids->at(row);
      if (std::find(ids.begin(), ids.end(), group) != ids.end())
        std::cout << "lane " << lane << ", observed light group " << group << '\n';
    }
  }
}
```

For a matching row, `element_offsets->at(row)` and `element_offsets->at(row + 1)`
bound its element rows. Inspect the corresponding colors, shapes and statuses.
One group may have several active lamps. An empty list of mapped IDs and a
mapped group missing from this frame are distinct cases.

## Exchange a map once

With a loaded map attached to `scene`, send the static resource once, then send
each Scene message separately. Include `<t4_scene/protobuf/maps.hpp>` and link
`t4scene::protobuf_maps`.

```cpp
namespace codec = t4::scene::protobuf;
codec::MapResourceStore sender;
auto resource = sender.export_map(scene.map->lanelet_map);
auto message = codec::to_proto(scene, sender);

codec::MapResourceStore receiver;
receiver.register_resource(resource);
auto restored = codec::from_proto(message, receiver);
```

The default encoding is OSM for C++/Python exchange. For C++ workers with
compatible Lanelet2 and Boost versions, pass
`t4::devkit::experimental::v1::MapResource::LANELET2_BIN` to the sender’s constructor.
The receiver reads the encoding from the resource. Both endpoints need support
for the map's regulatory element types.

Keep the stores alive while processing subsequent windows. When a worker has
already loaded an immutable map and has the resource previously exported from
it, `sender.adopt(native_map, saved_resource)` binds the pair after checking
encoding, projection and digest. The caller supplies matching geometry. Select
the saved encoding to re-export its bytes. See the [native map example](tests/native_map_test.cpp)
and the [cross-language exchange example](../tests/map_exchange.cpp).

By default the store holds ten distinct encoded resources. Reading a resource
refreshes its eviction priority. Exporting a previously registered encoding
reuses its bytes and selects it for subsequent Scene references. Adopting a
resource binds its hash to the supplied native map.
