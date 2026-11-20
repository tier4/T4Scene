// With input paths, receive a Python native map and re-encode it with C++.
#include <fstream>
#include <iostream>
#include <t4_scene/lanelet_map.hpp>
#include <t4_scene/protobuf/maps.hpp>

namespace codec = t4::scene::protobuf;
namespace wire = t4::devkit::experimental::v1;
using namespace t4::scene;

int main(int argc, char **argv) {
  try {
    wire::MapResource resource;
    wire::T4Scene message;
    codec::MapResourceStore receiver;
    if (argc != 5)
      return 2;
    std::ifstream map_input(argv[1], std::ios::binary),
        scene_input(argv[2], std::ios::binary);
    if (!resource.ParseFromIstream(&map_input) ||
        !message.ParseFromIstream(&scene_input))
      throw std::runtime_error("invalid map or scene message");
    receiver.register_resource(resource);
    auto scene = codec::from_proto(message, receiver);
    auto native = scene.map.value().lanelet_map;
    if (!native || native->pointLayer.get(1).x() != 100 ||
        scene.slice_time(0, 1).map->lanelet_map != native ||
        codec::from_proto(message, receiver).map->lanelet_map != native)
      throw std::runtime_error("map geometry or sharing lost");

    if (traffic_light_group_ids(*scene.map, 20) != std::vector<int64_t>{30})
      throw std::runtime_error("lane-to-light association lost");
    // Relay the Python scene through a native C++ archive before returning OSM.
    codec::MapResourceStore binary_sender(wire::MapResource::LANELET2_BIN),
        binary_receiver;
    auto archive = binary_sender.export_map(native);
    binary_receiver.register_resource(archive);
    auto binary_scene = codec::from_proto(codec::to_proto(scene, binary_sender),
                                          binary_receiver);
    native = binary_scene.map->lanelet_map;
    codec::MapResourceStore outgoing;
    auto encoded = outgoing.export_map(native);
    std::ofstream map_out(argv[3], std::ios::binary),
        scene_out(argv[4], std::ios::binary);
    if (!encoded.SerializeToOstream(&map_out) ||
        !codec::to_proto(binary_scene, outgoing).SerializeToOstream(&scene_out))
      throw std::runtime_error("cannot write map or scene");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
