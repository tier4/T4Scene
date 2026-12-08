#include <algorithm>
#include <array>
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <t4_scene/protobuf/scene.hpp>
#include <t4scene_generation/generator.hpp>
namespace py = pybind11;
using t4scene::SceneMetadata;
using t4scene::T4Scene;
using t4scene::ros2::generation::SceneBuilder;
namespace {
template <class Msg> Msg decode(const py::bytes &data) {
  std::string bytes = data;
  // CDR begins with four bytes of encapsulation metadata.
  if (bytes.size() < 4)
    throw std::invalid_argument("truncated CDR header");
  rclcpp::SerializedMessage buffer(bytes.size());
  auto &raw = buffer.get_rcl_serialized_message();
  std::memcpy(raw.buffer, bytes.data(), bytes.size());
  raw.buffer_length = bytes.size();
  Msg msg;
  rclcpp::Serialization<Msg>().deserialize_message(&buffer, &msg);
  return msg;
}
SceneMetadata metadata(const py::object &value) {
  if (value.is_none())
    return {};
  if (py::isinstance<py::str>(value))
    return {value.cast<std::string>()};
  SceneMetadata out;
  out.scene_id = value.attr("scene_id").cast<std::string>();
  out.recording_id =
      value.attr("recording_id").cast<std::optional<std::string>>();
  out.vehicle_id = value.attr("vehicle_id").cast<std::optional<std::string>>();
  const auto source = value.attr("object_annotation_source");
  if (!source.is_none()) {
    t4scene::protobuf::SceneMetadata::ObjectAnnotationSource parsed;
    if (!t4scene::protobuf::SceneMetadata::ObjectAnnotationSource_Parse(
            source.attr("upper")().cast<std::string>(), &parsed))
      throw std::invalid_argument("unknown object annotation source");
    out.object_annotation_source =
        static_cast<t4scene::ObjectAnnotationSource>(parsed);
  }
  out.tags = value.attr("tags").cast<std::vector<std::string>>();
  return out;
}
py::bytes snapshot(const T4Scene &scene) {
  // The builder has already prepared the Scene for this internal transfer.
  t4scene::protobuf::T4Scene message;
  t4scene::protobuf::record_io::write(scene, message);
  return py::bytes(message.SerializeAsString());
}
py::tuple snapshot(const t4scene::ros2::generation::SceneWithOutputs &result) {
  t4scene::protobuf::PerceptionOutputs outputs;
  t4scene::protobuf::record_io::write(result.outputs, outputs);
  return py::make_tuple(snapshot(result.scene),
                        py::bytes(outputs.SerializeAsString()));
}
template <class Msg>
void bind_message(py::class_<SceneBuilder> &api, const std::string &name) {
  api.def(("ingest_" + name).c_str(),
          [](SceneBuilder &b, const py::bytes &payload, int64_t received) {
            return b.ingest(decode<Msg>(payload), received);
          });
  if constexpr (std::is_same_v<Msg,
                               autoware_perception_msgs::msg::TrackedObjects>) {
    api.def("convert_annotations", [](const SceneBuilder &b,
                                      const py::bytes &payload,
                                      const py::object &id, bool include) {
      return snapshot(b.convert(decode<Msg>(payload), metadata(id), include));
    });
    api.def("convert_annotations_with_outputs",
            [](const SceneBuilder &b, const py::bytes &payload,
               const py::object &id, bool include) {
              return snapshot(b.convert_with_outputs(decode<Msg>(payload),
                                                     metadata(id), include));
            });
  } else {
    api.def(("convert_" + name).c_str(),
            [](const SceneBuilder &b, const py::bytes &payload,
               const py::object &id) {
              return snapshot(b.convert(decode<Msg>(payload), metadata(id)));
            });
  }
}
} // namespace
PYBIND11_MODULE(_native, m) {
  py::class_<SceneBuilder> api(m, "Builder");
  bind_message<nav_msgs::msg::Odometry>(api, "odometry");
  bind_message<autoware_vehicle_msgs::msg::SteeringReport>(api, "steering");
  bind_message<autoware_vehicle_msgs::msg::TurnIndicatorsReport>(api,
                                                                 "indicator");
  bind_message<autoware_perception_msgs::msg::TrackedObjects>(api,
                                                              "annotations");
  bind_message<autoware_perception_msgs::msg::TrafficLightGroupArray>(
      api, "traffic_lights");
  bind_message<autoware_planning_msgs::msg::LaneletRoute>(api, "route");
  bind_message<geometry_msgs::msg::AccelWithCovarianceStamped>(api,
                                                               "acceleration");
  using namespace t4scene::ros2::generation;
  m.def(
      "convert_perception_output",
      [](const py::bytes &payload, const BoxExpansion &expansion,
         const std::optional<t4scene::Transform3D> &transform) {
        t4scene::protobuf::PerceptionOutput result;
        t4scene::protobuf::record_io::write(
            convert_perception_output(
                decode<autoware_perception_msgs::msg::TrackedObjects>(payload),
                expansion, transform),
            result);
        return py::bytes(result.SerializeAsString());
      });
  api.def(py::init<const std::filesystem::path &, BoxExpansion>(),
          py::arg("config"), py::arg("box_expansion") = BoxExpansion{})
      .def_static("from_yaml", &SceneBuilder::from_yaml)
      .def_static(
          "open_bag",
          py::overload_cast<const std::filesystem::path &,
                            const std::filesystem::path &, BoxExpansion>(
              &open_bag),
          py::arg("bag"), py::arg("config"),
          py::arg("box_expansion") = BoxExpansion{},
          py::call_guard<py::gil_scoped_release>())
      .def("window",
           [](const SceneBuilder &b, int64_t anchor, const py::object &id,
              std::optional<int64_t> through, bool include) {
             return snapshot(
                 b.build_window(anchor, metadata(id), through, include));
           })
      .def("window_with_outputs",
           [](const SceneBuilder &b, int64_t anchor, const py::object &id,
              std::optional<int64_t> through, bool include) {
             return snapshot(b.build_window_with_outputs(anchor, metadata(id),
                                                         through, include));
           })
      .def("recorded_window",
           [](const SceneBuilder &b, int64_t anchor, const py::object &id,
              std::optional<int64_t> through, bool include) {
             return snapshot(b.build_recorded_window(anchor, metadata(id),
                                                     through, include));
           })
      .def("recorded_window_with_outputs",
           [](const SceneBuilder &b, int64_t anchor, const py::object &id,
              std::optional<int64_t> through, bool include) {
             return snapshot(b.build_recorded_window_with_outputs(
                 anchor, metadata(id), through, include));
           })
      .def("latest_window",
           [](const SceneBuilder &b, const py::object &id, bool include) {
             return snapshot(b.build_latest_window(metadata(id), include));
           })
      .def("latest_window_with_outputs",
           [](const SceneBuilder &b, const py::object &id, bool include) {
             return snapshot(
                 b.build_latest_window_with_outputs(metadata(id), include));
           })
      .def("range",
           [](const SceneBuilder &b, const py::object &id,
              std::optional<int64_t> start, std::optional<int64_t> end,
              bool include) {
             return snapshot(b.build_range(metadata(id), start, end, include));
           })
      .def("range_with_outputs",
           [](const SceneBuilder &b, const py::object &id,
              std::optional<int64_t> start, std::optional<int64_t> end,
              bool include) {
             return snapshot(
                 b.build_range_with_outputs(metadata(id), start, end, include));
           })
      .def("window_anchors", &SceneBuilder::window_anchors)
      .def("observation_timestamps_ns",
           [](const SceneBuilder &b, const std::string &component) {
             auto stamps = [&] {
               py::gil_scoped_release release;
               return b.observation_timestamps_ns(component);
             }();
             py::array_t<int64_t> result(std::array<py::ssize_t, 1>{
                 static_cast<py::ssize_t>(stamps.size())});
             std::copy(stamps.begin(), stamps.end(), result.mutable_data());
             return result;
           })
      .def("odometry_positions",
           [](const SceneBuilder &b) {
             auto positions = [&] {
               py::gil_scoped_release release;
               return b.odometry_positions();
             }();
             py::array_t<double> result(std::array<py::ssize_t, 2>{
                 static_cast<py::ssize_t>(positions.size()), 3});
             auto *data = result.mutable_data();
             for (const auto &position : positions)
               data = std::copy(position.begin(), position.end(), data);
             return result;
           })
      .def("topic", &SceneBuilder::topic)
      .def("reset", &SceneBuilder::reset)
      .def("discard_before", &SceneBuilder::discard_before);
}
