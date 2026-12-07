#include <iostream>
#include <t4_scene/protobuf/maps.hpp>

namespace codec = t4scene::protobuf;
namespace wire = ::t4scene::protobuf;
using namespace t4scene;

static void check_map_exchange(wire::MapResource::Encoding encoding) {
  wire::MapResource resource;
  wire::T4Scene message;
  codec::MapResourceStore sender(encoding), receiver;
  {
    auto map = std::make_shared<lanelet::LaneletMap>();
    map->add(lanelet::Point3d(1, 100, 102, 3));
    T4Scene scene;
    scene.scene_metadata.scene_id = "native-map";
    scene.timestamps_ns = Array<int64_t>::from_values({10, 20}, {2});
    scene.map.emplace();
    scene.map->scope = MapScope::Full;
    scene.map->has_elevation = true;
    scene.map->lanelet_map = map;
    if (scene.current_frame().map->lanelet_map != map)
      throw std::runtime_error("frame lost native map");
    resource = sender.export_map(map);
    message = codec::to_proto(scene, sender);
  }
  receiver.register_resource(resource);
  auto scene = codec::from_proto(message, receiver);
  auto native = scene.map.value().lanelet_map;
  if (!native || native->pointLayer.get(1).x() != 100 ||
      scene.slice_time(0, 1).map->lanelet_map != native ||
      codec::from_proto(message, receiver).map->lanelet_map != native)
    throw std::runtime_error("map geometry or sharing lost");

  codec::MapResourceStore restarted(encoding);
  if (resource.encoding() != encoding ||
      restarted.adopt(native, resource) != resource.sha256() ||
      restarted.export_map(native).SerializeAsString() !=
          resource.SerializeAsString() ||
      restarted.resolve(resource.sha256()) != native ||
      codec::to_proto(scene, restarted).map().sha256() != resource.sha256())
    throw std::runtime_error(
        "adoption failed to reuse the saved bytes and loaded map");

  // A worker may have loaded the other encoding since it cached its output.
  const auto other_encoding = encoding == wire::MapResource::LANELET2_OSM
                                  ? wire::MapResource::LANELET2_BIN
                                  : wire::MapResource::LANELET2_OSM;
  auto other = codec::encode_map(*native, other_encoding);
  restarted.adopt(native, other);
  if (restarted.key_for(native) != other.sha256() ||
      restarted.export_map(native).sha256() != resource.sha256() ||
      restarted.key_for(native) != resource.sha256())
    throw std::runtime_error(
        "re-export lost the saved resource or its reference");

  // Resolving an older encoding keeps it hot without changing the preferred
  // binding.
  codec::MapResourceStore bounded(encoding, 2);
  bounded.adopt(native, resource);
  bounded.adopt(native, other);
  bounded.resolve(resource.sha256());
  auto third_map = std::make_shared<lanelet::LaneletMap>();
  third_map->add(lanelet::Point3d(70, 5, 6, 0));
  bounded.export_map(third_map);
  if (bounded.key_for(native) != resource.sha256())
    throw std::runtime_error("lookup did not refresh cache recency");
  try {
    bounded.resolve(other.sha256());
    throw std::runtime_error("least recently used encoding survived eviction");
  } catch (const std::out_of_range &) {
  }

  auto damaged = resource;
  damaged.mutable_data()->append("x");
  try {
    receiver.register_resource(damaged);
    throw std::runtime_error("corrupted resource accepted");
  } catch (const std::invalid_argument &) {
  }

  try {
    restarted.adopt(native, damaged);
    throw std::runtime_error("corrupt resource adopted");
  } catch (const std::invalid_argument &) {
  }
}

static void check_default_capacity(codec::MapResourceStore store) {
  std::vector<std::string> keys;
  for (int i = 1; i <= 11; ++i) {
    auto map = std::make_shared<lanelet::LaneletMap>();
    map->add(lanelet::Point3d(i, i, 0, 0));
    keys.push_back(store.export_map(map).sha256());
  }
  for (std::size_t i = 1; i < keys.size(); ++i)
    store.resolve(keys[i]);
  try {
    store.resolve(keys.front());
    throw std::runtime_error("default store retained an eleventh resource");
  } catch (const std::out_of_range &) {
  }
}

static void check_equivalent_native_maps() {
  codec::MapResourceStore store(1);
  auto first = std::make_shared<lanelet::LaneletMap>();
  auto second = std::make_shared<lanelet::LaneletMap>();
  first->add(lanelet::Point3d(1, 10, 20, 30));
  second->add(lanelet::Point3d(1, 10, 20, 30));
  const auto resource = store.export_map(first);
  const auto duplicate = store.export_map(second);
  if (resource.sha256() != duplicate.sha256() ||
      store.key_for(first) != resource.sha256() ||
      store.key_for(second) != resource.sha256())
    throw std::runtime_error("equivalent geometry lost its native binding");

  auto replacement = std::make_shared<lanelet::LaneletMap>();
  replacement->add(lanelet::Point3d(2, 10, 20, 30));
  store.export_map(replacement);
  for (const auto &map : {first, second}) {
    try {
      store.key_for(map);
      throw std::runtime_error("eviction left a stale native binding");
    } catch (const std::out_of_range &) {
    }
  }
}

int main() {
  try {
    check_equivalent_native_maps();
    check_default_capacity(codec::MapResourceStore{});
    check_default_capacity(
        codec::MapResourceStore{wire::MapResource::LANELET2_BIN});
    check_map_exchange(wire::MapResource::LANELET2_OSM);
    check_map_exchange(wire::MapResource::LANELET2_BIN);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
