#pragma once

#include <deque>
#include <lanelet2_core/LaneletMap.h>
#include <t4_scene/protobuf/scene.hpp>

namespace t4scene::protobuf {
lanelet::LaneletMapPtr decode_map(const wire::MapResource &resource);
wire::MapResource encode_map(const lanelet::LaneletMap &map);
wire::MapResource encode_map(const lanelet::LaneletMap &map,
                             wire::MapResource::Encoding encoding);

// Caller-owned, bounded cache for immutable maps. Use within one execution
// context or synchronize access for concurrent store access.
class MapResourceStore {
public:
  explicit MapResourceStore(std::size_t capacity = 10);
  explicit MapResourceStore(wire::MapResource::Encoding encoding,
                            std::size_t capacity = 10);
  wire::MapResource export_map(std::shared_ptr<const lanelet::LaneletMap> map);
  // The caller supplies a resource previously exported from this immutable map.
  std::string adopt(std::shared_ptr<const lanelet::LaneletMap> map,
                    const wire::MapResource &resource);
  void register_resource(const wire::MapResource &resource);
  std::shared_ptr<const lanelet::LaneletMap>
  resolve(const std::string &key) const;
  std::string
  key_for(const std::shared_ptr<const lanelet::LaneletMap> &map) const;

private:
  struct Entry {
    std::shared_ptr<const lanelet::LaneletMap> map;
    wire::MapResource resource;
  };
  struct Binding {
    std::weak_ptr<const lanelet::LaneletMap> map;
    std::string key;
  };
  void add(Entry entry);
  void bind(const std::shared_ptr<const lanelet::LaneletMap> &map,
            const std::string &key);
  void touch(const std::string &key) const;
  // Access recency for eviction is independent of the preferred export binding.
  mutable std::deque<std::string> recency_;
  wire::MapResource::Encoding encoding_;
  std::size_t capacity_;
  std::deque<Entry> entries_;
  std::deque<Binding> bindings_;
};

inline wire::T4Scene to_proto(const ::t4scene::T4Scene &scene,
                              const MapResourceStore &maps) {
  if (!scene.map || !scene.map->lanelet_map)
    return to_proto(scene);
  scene.validate();
  wire::T4Scene message;
  const auto key = maps.key_for(scene.map->lanelet_map);
  record_io::write(scene, message, &key);
  return message;
}

inline ::t4scene::T4Scene from_proto(const wire::T4Scene &message,
                                     const MapResourceStore &maps) {
  auto scene = from_proto(message);
  if (scene.map)
    scene.map->lanelet_map = maps.resolve(scene.map->sha256);
  return scene;
}
} // namespace t4scene::protobuf
