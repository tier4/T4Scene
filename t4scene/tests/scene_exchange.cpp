// Executable used by Python tests to exercise an independently installed C++
// SDK.
#include <fstream>
#include <iostream>
#include <iterator>
#include <t4_scene/protobuf/messages.hpp>
#include <t4_scene/protobuf/scene.hpp>
#include <t4_scene/protobuf/tag_sets.hpp>
#include <t4_scene/requirements.hpp>

namespace codec = t4scene::protobuf;
namespace wire = ::t4scene::protobuf;
using namespace t4scene;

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

std::string read_file(const char *path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open input");
  return std::string(std::istreambuf_iterator<char>(input), {});
}

void write_file(const char *path, const std::string &bytes) {
  std::ofstream output(path, std::ios::binary);
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!output)
    throw std::runtime_error("cannot write output");
}

// Decode the plans in INPUT.pb, or make one natively, and encode them again.
void exchange_outputs(const std::string &input, const char *output) {
  T4SceneOutputs batch;
  if (input == "--make") {
    T4Scene scene = native_scene();
    batch.scene_id = scene.scene_metadata.scene_id;
    auto output = SceneOutput::for_scene(scene);
    output.planning_output = PlanningOutput{
        100, Array<double>::from_values({1, 0, 0, 2, 0.5, 0.1}, {1, 2, 3})};
    batch.outputs.push_back(output);
    const auto *found = batch.find(scene);
    if (!found ||
        found->planning_output->timestamps_ns(found->timestamp_ns).at(1) != 400)
      throw std::runtime_error("plan pose times do not follow its anchor");
  } else {
    auto message = codec::parse<wire::T4SceneOutputs>(read_file(input.c_str()));
    batch = codec::from_proto(message);
    message.Clear(); // Decoded arrays must not depend on the message lifetime.
  }
  write_file(output, codec::serialize(codec::to_proto(batch)));
}

// --tags IN OUT: decode a tag set and encode it again.
// --project TAGS SCENE OUT window|anchor: the Scene with the tags the set
// projects.
int tag_modes(int argc, char **argv) {
  const std::string mode = argv[1];
  if (mode == "--tags" && argc == 4) {
    auto tags =
        codec::from_proto(codec::parse<wire::T4SceneTags>(read_file(argv[2])));
    write_file(argv[3], codec::serialize(codec::to_proto(tags)));
    return 0;
  }
  if (mode == "--project" && argc == 6) {
    auto tags =
        codec::from_proto(codec::parse<wire::T4SceneTags>(read_file(argv[2])));
    auto scene =
        codec::from_proto(codec::parse<wire::T4Scene>(read_file(argv[3])));
    const std::string scope = argv[5];
    if (scope != "window" && scope != "anchor")
      throw std::invalid_argument("scope must be window or anchor");
    std::string labels;
    for (const auto &label :
         scene_tags(tags, scene,
                    scope == "window" ? TagScope::Window : TagScope::Anchor))
      labels += label + "\n";
    write_file(argv[4], labels);
    return 0;
  }
  return -1;
}

int main(int argc, char **argv) {
  try {
    if (argc == 4 && std::string(argv[1]) == "--legacy-tags") {
      auto tags = codec::tags_from_legacy_scene(
          codec::parse<wire::T4Scene>(read_file(argv[2])));
      write_file(argv[3], codec::serialize(codec::to_proto(tags)));
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--output") {
      auto output = codec::from_proto(
          codec::parse<wire::SceneOutput>(read_file(argv[2])));
      write_file(argv[3], codec::serialize(codec::to_proto(output)));
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--outputs") {
      exchange_outputs(argv[2], argv[3]);
      return 0;
    }
    if (argc >= 2 && (std::string(argv[1]) == "--tags" ||
                      std::string(argv[1]) == "--project")) {
      const int status = tag_modes(argc, argv);
      if (status < 0)
        throw std::invalid_argument(
            "usage: --tags IN OUT | --project TAGS SCENE OUT SCOPE");
      return status;
    }
    const bool check_fields = argc >= 3 && std::string(argv[2]) == "--require";
    if (!check_fields && argc != 3 && argc != 5 && argc != 6)
      throw std::invalid_argument(
          "usage: scene_exchange INPUT.pb|--make "
          "OUTPUT.pb [START STOP | X Y YAW] or INPUT.pb --require [FIELD ...] "
          "or --outputs INPUT.pb|--make OUTPUT.pb");
    T4Scene scene;
    if (std::string(argv[1]) == "--make") {
      scene = native_scene();
    } else {
      auto message = codec::parse<wire::T4Scene>(read_file(argv[1]));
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
          Pose2D{std::stod(argv[3]), std::stod(argv[4]), std::stod(argv[5])},
          [](const ModelData &, const Transform3D &m) {
            return ModelData{
                {"old_to_new", NumericArray{Array<double>::from_values(
                                   {m.begin(), m.end()}, {4, 4})}}};
          });
      if (map_to_scene(scene) != map_to_scene(scene.current_frame()))
        throw std::runtime_error("inconsistent map registration");
    }
    write_file(argv[2], codec::serialize(codec::to_proto(scene)));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
