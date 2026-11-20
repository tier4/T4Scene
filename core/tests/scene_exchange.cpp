// Executable used by Python tests to exercise an independently installed C++
// SDK.
#include <fstream>
#include <iostream>
#include <iterator>
#include <t4_scene/protobuf/messages.hpp>
#include <t4_scene/protobuf/scene.hpp>
#include <t4_scene/requirements.hpp>

namespace codec = t4::scene::protobuf;
namespace wire = t4::devkit::experimental::v1;
using namespace t4::scene;

T4Scene native_scene() {
  T4Scene scene;
  scene.scene_metadata.scene_id = "native-computation";
  scene.timestamps_ns = Array<int64_t>::from_values({100, 200}, {2});
  scene.current_index = 1;
  scene.ego.emplace();
  scene.ego->velocities_3d =
      Array<double>::from_values({1, 2, 0, 4, 5, 6}, {2, 3});
  scene.ego->velocities_3d->set_mask({0, 0, 1, 0, 0, 0});
  auto edited = scene;
  edited.ego->velocities_3d = edited.ego->velocities_3d->clone();
  edited.ego->velocities_3d->set(3, 40);
  if (scene.ego->velocities_3d->at(3) != 4)
    throw std::runtime_error("clone changed source storage");
  edited.model_data.emplace();
  edited.model_data->emplace(
      "features", NumericArray{Array<float>::from_values({1, 2}, {1, 2})});
  return edited;
}

int main(int argc, char **argv) {
  try {
    const bool check_fields = argc >= 3 && std::string(argv[2]) == "--require";
    if (!check_fields && argc != 3 && argc != 5 && argc != 6)
      throw std::invalid_argument(
          "usage: scene_exchange INPUT.pb|--make "
          "OUTPUT.pb [START STOP | X Y YAW] or INPUT.pb --require [FIELD ...]");
    T4Scene scene;
    if (std::string(argv[1]) == "--make") {
      scene = native_scene();
    } else {
      std::ifstream input(argv[1], std::ios::binary);
      if (!input)
        throw std::runtime_error("cannot open input");
      auto message = codec::parse<wire::T4Scene>(
          std::string(std::istreambuf_iterator<char>(input), {}));
      scene = codec::from_proto(message);
      message
          .Clear(); // Decoded arrays must not depend on the message lifetime.
    }
    if (check_fields) {
      const SceneRequirements::Fields fields(argv + 3, argv + argc);
      SceneRequirements{fields}.validate(scene);
      return 0;
    }
    for (std::size_t i = 0; i < scene.size(); ++i) {
      auto frame = scene.frame_at(i);
      if (bool(frame.model_data) !=
          (i == scene.current_index && bool(scene.model_data)))
        throw std::runtime_error("only the current frame carries model_data");
    }
    if (argc == 5) {
      scene = scene.slice_time(std::stoull(argv[3]), std::stoull(argv[4]),
                               [](const ModelData &, std::size_t, std::size_t) {
                                 return std::nullopt;
                               });
    }
    if (argc == 6) {
      scene = scene.reanchor(
          Vector3{std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5])},
          [](const ModelData &, const Transform3D &m) {
            return ModelData{
                {"old_to_new", NumericArray{Array<double>::from_values(
                                   {m.begin(), m.end()}, {4, 4})}}};
          });
      if (map_to_scene(scene) != map_to_scene(scene.current_frame()))
        throw std::runtime_error("inconsistent map registration");
    }
    const auto bytes = codec::serialize(codec::to_proto(scene));
    std::ofstream output(argv[2], std::ios::binary);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!output)
      throw std::runtime_error("cannot write output");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
