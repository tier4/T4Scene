#pragma once
#include <limits>
#include <t4_scene/protobuf/control_output.hpp>
#include <t4_scene/protobuf/control_outputs.pb.h>
#include <t4_scene/protobuf/perception_output.pb.h>
#include <t4_scene/protobuf/planning_output.pb.h>

#include <algorithm>
#include <cstring>
#include <t4_scene/protobuf/arrays.hpp>
#include <t4_scene/protobuf/model_data.hpp>
#include <t4_scene/protobuf/t4_scene.pb.h>
#include <t4_scene/scene.hpp>
#include <type_traits>

namespace t4scene::protobuf {
namespace record_io {
template <typename T>
void write(const ::t4scene::Array<T> &value, wire::NumericArray &out) {
  out.Clear();
  out.set_dtype(dtype<T>());
  for (auto dim : value.shape())
    out.add_shape(dim);
  if constexpr (!std::is_same_v<T, bool>) {
    if (value.size() && !value.has_mask() && little_endian()) {
      out.mutable_data()->assign(reinterpret_cast<const char *>(value.data()),
                                 value.size() * sizeof(T));
      return;
    }
  }
  std::string bytes(value.size() * sizeof(T), '\0');
  std::string mask;
  if (value.has_mask())
    mask.resize(value.size(), '\0');
  for (std::size_t i = 0; i < value.size(); ++i) {
    const bool missing = value.masked(i);
    if (value.has_mask())
      mask[i] = missing;
    if (missing)
      continue;
    T element = value.at(i);
    char raw[sizeof(T)];
    std::memcpy(raw, &element, sizeof(T));
    if (!little_endian())
      std::reverse(raw, raw + sizeof(T));
    std::memcpy(bytes.data() + i * sizeof(T), raw, sizeof(T));
  }
  out.set_data(std::move(bytes));
  if (value.has_mask())
    out.set_mask(std::move(mask));
}
template <typename T>
::t4scene::Array<T> read_array(const wire::NumericArray &in) {
  const ArrayView<T> checked(in);
  ::t4scene::Array<T> out(
      std::vector<uint64_t>(in.shape().begin(), in.shape().end()));
  T *data = out.mutable_data();
  if constexpr (!std::is_same_v<T, bool>) {
    if (checked.size() && !in.has_mask() && little_endian()) {
      std::memcpy(data, in.data().data(), in.data().size());
      return out;
    }
  }
  for (std::size_t i = 0; i < checked.size(); ++i)
    if (!checked.masked(i))
      data[i] = checked.at(i);
  if (in.has_mask())
    out.set_mask({in.mask().begin(), in.mask().end()});
  return out;
}
inline void write(const ::t4scene::NumericArray &value,
                  wire::NumericArray &out) {
  std::visit([&](const auto &array) { write(array, out); }, value);
}
inline ::t4scene::NumericArray read_numeric(const wire::NumericArray &in) {
  switch (in.dtype()) {
  case wire::NumericArray::BOOL:
    return read_array<bool>(in);
  case wire::NumericArray::INT8:
    return read_array<int8_t>(in);
  case wire::NumericArray::INT16:
    return read_array<int16_t>(in);
  case wire::NumericArray::INT32:
    return read_array<int32_t>(in);
  case wire::NumericArray::INT64:
    return read_array<int64_t>(in);
  case wire::NumericArray::UINT8:
    return read_array<uint8_t>(in);
  case wire::NumericArray::UINT16:
    return read_array<uint16_t>(in);
  case wire::NumericArray::UINT32:
    return read_array<uint32_t>(in);
  case wire::NumericArray::UINT64:
    return read_array<uint64_t>(in);
  case wire::NumericArray::FLOAT16:
    return read_array<::t4scene::Float16>(in);
  case wire::NumericArray::FLOAT32:
    return read_array<float>(in);
  case wire::NumericArray::FLOAT64:
    return read_array<double>(in);
  default:
    throw std::invalid_argument("unsupported array dtype");
  }
}
inline void write(const ::t4scene::Vector3 &in, wire::Vector3 &out) {
  out.set_x(in[0]);
  out.set_y(in[1]);
  out.set_z(in[2]);
}
inline ::t4scene::Vector3 read(const wire::Vector3 &in) {
  return {in.x(), in.y(), in.z()};
}
inline void write(const ::t4scene::Matrix3x3 &in, wire::Matrix3x3 &out) {
  out.set_m00(in[0]);
  out.set_m01(in[1]);
  out.set_m02(in[2]);
  out.set_m10(in[3]);
  out.set_m11(in[4]);
  out.set_m12(in[5]);
  out.set_m20(in[6]);
  out.set_m21(in[7]);
  out.set_m22(in[8]);
}
inline ::t4scene::Matrix3x3 read(const wire::Matrix3x3 &in) {
  return {in.m00(), in.m01(), in.m02(), in.m10(), in.m11(),
          in.m12(), in.m20(), in.m21(), in.m22()};
}
inline void write(const ::t4scene::Pose2D &in, wire::Pose2D &out) {
  out.set_x(in[0]);
  out.set_y(in[1]);
  out.set_cos_yaw(std::cos(in[2]));
  out.set_sin_yaw(std::sin(in[2]));
}
inline ::t4scene::Pose2D read(const wire::Pose2D &in) {
  const double c = in.cos_yaw(), s = in.sin_yaw();
  require(scene_detail::close(c * c + s * s, 1, 1e-8), "invalid planar origin");
  return {in.x(), in.y(), std::atan2(s, c)};
}
inline void write(const ::t4scene::Transform3D &in,
                  wire::RigidTransform3D &out) {
  scene_detail::check_pose(in.data());
  write(::t4scene::Matrix3x3{in[0], in[1], in[2], in[4], in[5], in[6], in[8],
                             in[9], in[10]},
        *out.mutable_rotation());
  write(::t4scene::Vector3{in[3], in[7], in[11]}, *out.mutable_translation());
}
inline ::t4scene::Transform3D read(const wire::RigidTransform3D &in) {
  require(in.has_rotation() && in.has_translation(),
          "incomplete rigid transform");
  const auto r = read(in.rotation());
  const auto t = read(in.translation());
  return {r[0], r[1], r[2], t[0], r[3], r[4], r[5], t[1],
          r[6], r[7], r[8], t[2], 0,    0,    0,    1};
}
inline void write(const std::vector<std::optional<std::string>> &in,
                  wire::StringColumn &out) {
  out.Clear();
  for (const auto &id : in) {
    auto *row = out.add_values();
    if (id)
      row->set_value(*id);
  }
}
inline std::vector<std::optional<std::string>>
read(const wire::StringColumn &in) {
  std::vector<std::optional<std::string>> out;
  for (const auto &id : in.values())
    out.push_back(id.has_value() ? std::optional<std::string>(id.value())
                                 : std::nullopt);
  return out;
}
inline void write(const ::t4scene::ModelData &in, wire::ModelData &out) {
  out.Clear();
  for (const auto &[name, value] : in) {
    auto &entry = (*out.mutable_entries())[name];
    if (const auto *text = std::get_if<std::string>(&value))
      entry.set_text(*text);
    else
      write(std::get<::t4scene::NumericArray>(value), *entry.mutable_tensor());
  }
}
inline ::t4scene::ModelData read(const wire::ModelData &in) {
  validate_model_data(in);
  ::t4scene::ModelData out;
  for (const auto &[name, value] : in.entries()) {
    if (value.value_case() == wire::ModelDataValue::kText)
      out.emplace(name, value.text());
    else
      out.emplace(name, read_numeric(value.tensor()));
  }
  return out;
}
inline void write(const ::t4scene::SceneMetadata &in,
                  wire::SceneMetadata &out) {
  out.Clear();
  out.set_scene_id(in.scene_id);
  out.set_object_annotation_source(
      static_cast<wire::SceneMetadata::ObjectAnnotationSource>(
          in.object_annotation_source));
  if (in.recording_id) {
    out.set_recording_id(*in.recording_id);
  }
  if (in.vehicle_id) {
    out.set_vehicle_id(*in.vehicle_id);
  }
  for (const auto &tag : scene_detail::normalized_tags(in.tags))
    out.add_tags(tag);
}
inline ::t4scene::SceneMetadata read(const wire::SceneMetadata &in) {
  ::t4scene::SceneMetadata out;
  out.scene_id = in.scene_id();
  require(wire::SceneMetadata::ObjectAnnotationSource_IsValid(
              in.object_annotation_source()),
          "unknown object annotation source");
  out.object_annotation_source = static_cast<::t4scene::ObjectAnnotationSource>(
      in.object_annotation_source());
  if (in.has_recording_id()) {
    out.recording_id = in.recording_id();
  }
  if (in.has_vehicle_id()) {
    out.vehicle_id = in.vehicle_id();
  }
  out.tags.assign(in.tags().begin(), in.tags().end());
  out.tags = scene_detail::normalized_tags(out.tags);
  return out;
}
inline void write(const ::t4scene::EgoShape &in, wire::EgoShape &out) {
  out.Clear();
  if (in.length) {
    out.set_length(*in.length);
  }
  if (in.width) {
    out.set_width(*in.width);
  }
  if (in.wheel_base) {
    out.set_wheel_base(*in.wheel_base);
  }
  if (in.base_link_to_front) {
    out.set_base_link_to_front(*in.base_link_to_front);
  }
  if (in.base_link_to_rear_axle) {
    out.set_base_link_to_rear_axle(*in.base_link_to_rear_axle);
  }
}
inline ::t4scene::EgoShape read(const wire::EgoShape &in) {
  ::t4scene::EgoShape out;
  if (in.has_length()) {
    out.length = in.length();
  }
  if (in.has_width()) {
    out.width = in.width();
  }
  if (in.has_wheel_base()) {
    out.wheel_base = in.wheel_base();
  }
  if (in.has_base_link_to_front()) {
    out.base_link_to_front = in.base_link_to_front();
  }
  if (in.has_base_link_to_rear_axle()) {
    out.base_link_to_rear_axle = in.base_link_to_rear_axle();
  }
  return out;
}
inline void write(const ::t4scene::EgoSequence &in, wire::EgoSequence &out) {
  out.Clear();
  if (in.shape) {
    write(*in.shape, *out.mutable_shape());
  }
  if (in.available) {
    write(*in.available, *out.mutable_available());
  }
  if (in.tire_steering_angles) {
    write(*in.tire_steering_angles, *out.mutable_tire_steering_angles());
  }
  if (in.steering_wheel_angles) {
    write(*in.steering_wheel_angles, *out.mutable_steering_wheel_angles());
  }
  if (in.turn_indicators) {
    write(*in.turn_indicators, *out.mutable_turn_indicators());
  }
  if (in.poses_3d) {
    write(*in.poses_3d, *out.mutable_poses_3d());
  }
  if (in.odometry_timestamps_ns) {
    write(*in.odometry_timestamps_ns, *out.mutable_odometry_timestamps_ns());
  }
  if (in.acceleration_timestamps_ns) {
    write(*in.acceleration_timestamps_ns,
          *out.mutable_acceleration_timestamps_ns());
  }
  if (in.tire_steering_timestamps_ns) {
    write(*in.tire_steering_timestamps_ns,
          *out.mutable_tire_steering_timestamps_ns());
  }
  if (in.steering_wheel_timestamps_ns) {
    write(*in.steering_wheel_timestamps_ns,
          *out.mutable_steering_wheel_timestamps_ns());
  }
  if (in.turn_indicator_timestamps_ns) {
    write(*in.turn_indicator_timestamps_ns,
          *out.mutable_turn_indicator_timestamps_ns());
  }
  if (in.velocities_3d) {
    write(*in.velocities_3d, *out.mutable_velocities_3d());
  }
  if (in.accelerations_3d) {
    write(*in.accelerations_3d, *out.mutable_accelerations_3d());
  }
  if (in.angular_velocities_3d) {
    write(*in.angular_velocities_3d, *out.mutable_angular_velocities_3d());
  }
  if (in.position_covariances_3d) {
    write(*in.position_covariances_3d, *out.mutable_position_covariances_3d());
  }
}
inline ::t4scene::EgoSequence read(const wire::EgoSequence &in) {
  ::t4scene::EgoSequence out;
  if (in.has_shape()) {
    out.shape = read(in.shape());
  }
  if (in.has_available()) {
    out.available = read_array<bool>(in.available());
  }
  if (in.has_tire_steering_angles()) {
    out.tire_steering_angles = read_array<double>(in.tire_steering_angles());
  }
  if (in.has_steering_wheel_angles()) {
    out.steering_wheel_angles = read_array<double>(in.steering_wheel_angles());
  }
  if (in.has_turn_indicators()) {
    out.turn_indicators = read_array<int64_t>(in.turn_indicators());
  }
  if (in.has_poses_3d()) {
    out.poses_3d = read_array<double>(in.poses_3d());
  }
  if (in.has_odometry_timestamps_ns()) {
    out.odometry_timestamps_ns =
        read_array<int64_t>(in.odometry_timestamps_ns());
  }
  if (in.has_acceleration_timestamps_ns()) {
    out.acceleration_timestamps_ns =
        read_array<int64_t>(in.acceleration_timestamps_ns());
  }
  if (in.has_tire_steering_timestamps_ns()) {
    out.tire_steering_timestamps_ns =
        read_array<int64_t>(in.tire_steering_timestamps_ns());
  }
  if (in.has_steering_wheel_timestamps_ns()) {
    out.steering_wheel_timestamps_ns =
        read_array<int64_t>(in.steering_wheel_timestamps_ns());
  }
  if (in.has_turn_indicator_timestamps_ns()) {
    out.turn_indicator_timestamps_ns =
        read_array<int64_t>(in.turn_indicator_timestamps_ns());
  }
  if (in.has_velocities_3d()) {
    out.velocities_3d = read_array<double>(in.velocities_3d());
  }
  if (in.has_accelerations_3d()) {
    out.accelerations_3d = read_array<double>(in.accelerations_3d());
  }
  if (in.has_angular_velocities_3d()) {
    out.angular_velocities_3d = read_array<double>(in.angular_velocities_3d());
  }
  if (in.has_position_covariances_3d()) {
    out.position_covariances_3d =
        read_array<double>(in.position_covariances_3d());
  }
  return out;
}
inline void write(const ::t4scene::BoxObjects &in, wire::BoxObjects &out) {
  out.Clear();
  if (in.positions) {
    write(*in.positions, *out.mutable_positions());
  }
  if (in.headings) {
    write(*in.headings, *out.mutable_headings());
  }
  if (in.velocities) {
    write(*in.velocities, *out.mutable_velocities());
  }
  if (in.accelerations) {
    write(*in.accelerations, *out.mutable_accelerations());
  }
  if (in.labels) {
    write(*in.labels, *out.mutable_labels());
  }
  if (in.source_label)
    write(*in.source_label, *out.mutable_source_label());
  if (in.track_ids) {
    write(*in.track_ids, *out.mutable_track_ids());
  }
  if (in.orientations) {
    write(*in.orientations, *out.mutable_orientations());
  }
  if (in.dimensions) {
    write(*in.dimensions, *out.mutable_dimensions());
  }
}
inline ::t4scene::BoxObjects read(const wire::BoxObjects &in) {
  ::t4scene::BoxObjects out;
  if (in.has_positions()) {
    out.positions = read_array<double>(in.positions());
  }
  if (in.has_headings()) {
    out.headings = read_array<double>(in.headings());
  }
  if (in.has_velocities()) {
    out.velocities = read_array<double>(in.velocities());
  }
  if (in.has_accelerations()) {
    out.accelerations = read_array<double>(in.accelerations());
  }
  if (in.has_labels()) {
    out.labels = read_array<int64_t>(in.labels());
  }
  if (in.has_source_label())
    out.source_label = read_array<uint32_t>(in.source_label());
  if (in.has_track_ids()) {
    out.track_ids = read(in.track_ids());
  }
  if (in.has_orientations()) {
    out.orientations = read_array<double>(in.orientations());
  }
  if (in.has_dimensions()) {
    out.dimensions = read_array<double>(in.dimensions());
  }
  return out;
}
inline void write(const ::t4scene::CylinderObjects &in,
                  wire::CylinderObjects &out) {
  out.Clear();
  if (in.positions) {
    write(*in.positions, *out.mutable_positions());
  }
  if (in.headings) {
    write(*in.headings, *out.mutable_headings());
  }
  if (in.velocities) {
    write(*in.velocities, *out.mutable_velocities());
  }
  if (in.accelerations) {
    write(*in.accelerations, *out.mutable_accelerations());
  }
  if (in.labels) {
    write(*in.labels, *out.mutable_labels());
  }
  if (in.source_label)
    write(*in.source_label, *out.mutable_source_label());
  if (in.track_ids) {
    write(*in.track_ids, *out.mutable_track_ids());
  }
  if (in.orientations) {
    write(*in.orientations, *out.mutable_orientations());
  }
  if (in.dimensions) {
    write(*in.dimensions, *out.mutable_dimensions());
  }
}
inline ::t4scene::CylinderObjects read(const wire::CylinderObjects &in) {
  ::t4scene::CylinderObjects out;
  if (in.has_positions()) {
    out.positions = read_array<double>(in.positions());
  }
  if (in.has_headings()) {
    out.headings = read_array<double>(in.headings());
  }
  if (in.has_velocities()) {
    out.velocities = read_array<double>(in.velocities());
  }
  if (in.has_accelerations()) {
    out.accelerations = read_array<double>(in.accelerations());
  }
  if (in.has_labels()) {
    out.labels = read_array<int64_t>(in.labels());
  }
  if (in.has_source_label())
    out.source_label = read_array<uint32_t>(in.source_label());
  if (in.has_track_ids()) {
    out.track_ids = read(in.track_ids());
  }
  if (in.has_orientations()) {
    out.orientations = read_array<double>(in.orientations());
  }
  if (in.has_dimensions()) {
    out.dimensions = read_array<double>(in.dimensions());
  }
  return out;
}
inline void write(const ::t4scene::PolygonObjects &in,
                  wire::PolygonObjects &out) {
  out.Clear();
  if (in.positions) {
    write(*in.positions, *out.mutable_positions());
  }
  if (in.headings) {
    write(*in.headings, *out.mutable_headings());
  }
  if (in.velocities) {
    write(*in.velocities, *out.mutable_velocities());
  }
  if (in.accelerations) {
    write(*in.accelerations, *out.mutable_accelerations());
  }
  if (in.labels) {
    write(*in.labels, *out.mutable_labels());
  }
  if (in.source_label)
    write(*in.source_label, *out.mutable_source_label());
  if (in.track_ids) {
    write(*in.track_ids, *out.mutable_track_ids());
  }
  if (in.orientations) {
    write(*in.orientations, *out.mutable_orientations());
  }
  if (in.vertices) {
    write(*in.vertices, *out.mutable_vertices());
  }
  if (in.offsets) {
    write(*in.offsets, *out.mutable_offsets());
  }
  if (in.footprint_available) {
    write(*in.footprint_available, *out.mutable_footprint_available());
  }
  if (in.heights) {
    write(*in.heights, *out.mutable_heights());
  }
}
inline ::t4scene::PolygonObjects read(const wire::PolygonObjects &in) {
  ::t4scene::PolygonObjects out;
  if (in.has_positions()) {
    out.positions = read_array<double>(in.positions());
  }
  if (in.has_headings()) {
    out.headings = read_array<double>(in.headings());
  }
  if (in.has_velocities()) {
    out.velocities = read_array<double>(in.velocities());
  }
  if (in.has_accelerations()) {
    out.accelerations = read_array<double>(in.accelerations());
  }
  if (in.has_labels()) {
    out.labels = read_array<int64_t>(in.labels());
  }
  if (in.has_source_label())
    out.source_label = read_array<uint32_t>(in.source_label());
  if (in.has_track_ids()) {
    out.track_ids = read(in.track_ids());
  }
  if (in.has_orientations()) {
    out.orientations = read_array<double>(in.orientations());
  }
  if (in.has_vertices()) {
    out.vertices = read_array<double>(in.vertices());
  }
  if (in.has_offsets()) {
    out.offsets = read_array<int64_t>(in.offsets());
  }
  if (in.has_footprint_available()) {
    out.footprint_available = read_array<bool>(in.footprint_available());
  }
  if (in.has_heights()) {
    out.heights = read_array<double>(in.heights());
  }
  return out;
}
template <class Record, class Wire>
inline void write_source_vocabulary(const Record &in, Wire &out) {
  auto &names = *out.mutable_source_label_names();
  for (const auto &[id, name] : in.source_label_names)
    names[id] = name;
}
template <class Wire, class Record>
inline void read_source_vocabulary(const Wire &in, Record &out) {
  for (const auto &[id, name] : in.source_label_names())
    out.source_label_names.emplace(id, name);
}
inline void write(const ::t4scene::Objects &in, wire::Objects &out) {
  out.Clear();
  write_source_vocabulary(in, out);
  if (in.boxes) {
    write(*in.boxes, *out.mutable_boxes());
  }
  if (in.cylinders) {
    write(*in.cylinders, *out.mutable_cylinders());
  }
  if (in.polygons) {
    write(*in.polygons, *out.mutable_polygons());
  }
  if (in.timestamp_ns) {
    out.set_timestamp_ns(*in.timestamp_ns);
  }
}
inline ::t4scene::Objects read(const wire::Objects &in) {
  ::t4scene::Objects out;
  read_source_vocabulary(in, out);
  if (in.has_boxes()) {
    out.boxes = read(in.boxes());
  }
  if (in.has_cylinders()) {
    out.cylinders = read(in.cylinders());
  }
  if (in.has_polygons()) {
    out.polygons = read(in.polygons());
  }
  if (in.has_timestamp_ns()) {
    out.timestamp_ns = in.timestamp_ns();
  }
  return out;
}
template <class G, class W>
inline void write_detections(const ::t4scene::Detections<G> &in, W &out) {
  write(in.objects, *out.mutable_objects());
  if (in.label_probabilities)
    write(*in.label_probabilities, *out.mutable_label_probabilities());
  if (in.existence_probabilities)
    write(*in.existence_probabilities, *out.mutable_existence_probabilities());
}
template <class W> inline auto read_detections(const W &in) {
  require(in.has_objects(), "detection group requires objects");
  ::t4scene::Detections<decltype(read(in.objects()))> out{read(in.objects())};
  if (in.has_label_probabilities())
    out.label_probabilities = read_array<double>(in.label_probabilities());
  if (in.has_existence_probabilities())
    out.existence_probabilities =
        read_array<double>(in.existence_probabilities());
  return out;
}
inline void write(const ::t4scene::PerceptionOutput &in,
                  wire::PerceptionOutput &out) {
  out.set_timestamp_ns(in.timestamp_ns);
  if (in.boxes)
    write_detections(*in.boxes, *out.mutable_boxes());
  if (in.cylinders)
    write_detections(*in.cylinders, *out.mutable_cylinders());
  if (in.polygons)
    write_detections(*in.polygons, *out.mutable_polygons());
}
inline ::t4scene::PerceptionOutput read(const wire::PerceptionOutput &in) {
  ::t4scene::PerceptionOutput out;
  require(in.has_timestamp_ns(), "output timestamp_ns must be present");
  out.timestamp_ns = in.timestamp_ns();
  if (in.has_boxes())
    out.boxes = read_detections(in.boxes());
  if (in.has_cylinders())
    out.cylinders = read_detections(in.cylinders());
  if (in.has_polygons())
    out.polygons = read_detections(in.polygons());
  return out;
}
inline void write(const ::t4scene::ObjectSequence &in,
                  wire::ObjectSequence &out) {
  out.Clear();
  write_source_vocabulary(in, out);
  write(in.values, *out.mutable_values());
  write(in.available, *out.mutable_available());
  if (in.box_offsets) {
    write(*in.box_offsets, *out.mutable_box_offsets());
  }
  if (in.cylinder_offsets) {
    write(*in.cylinder_offsets, *out.mutable_cylinder_offsets());
  }
  if (in.polygon_offsets) {
    write(*in.polygon_offsets, *out.mutable_polygon_offsets());
  }
  if (in.timestamps_ns) {
    write(*in.timestamps_ns, *out.mutable_timestamps_ns());
  }
}
inline ::t4scene::ObjectSequence read(const wire::ObjectSequence &in) {
  ::t4scene::ObjectSequence out;
  read_source_vocabulary(in, out);
  require(in.has_values(), "ObjectSequence.values is required");
  out.values = read(in.values());
  require(in.has_available(), "ObjectSequence.available is required");
  out.available = read_array<bool>(in.available());
  if (in.has_box_offsets()) {
    out.box_offsets = read_array<int64_t>(in.box_offsets());
  }
  if (in.has_cylinder_offsets()) {
    out.cylinder_offsets = read_array<int64_t>(in.cylinder_offsets());
  }
  if (in.has_polygon_offsets()) {
    out.polygon_offsets = read_array<int64_t>(in.polygon_offsets());
  }
  if (in.has_timestamps_ns()) {
    out.timestamps_ns = read_array<int64_t>(in.timestamps_ns());
  }
  return out;
}
inline void write(const ::t4scene::MapData &in, wire::MapReference &out,
                  const std::string *resource_key) {
  out.Clear();
  require(!in.lanelet_map || resource_key,
          "encoding a loaded map requires a MapResourceStore");
  out.set_sha256(resource_key ? *resource_key : in.sha256);
  if (in.map_id) {
    out.set_map_id(*in.map_id);
  }
  if (in.global_origin) {
    write(*in.global_origin, *out.mutable_global_origin());
  }
  if (in.global_origin_3d) {
    write(*in.global_origin_3d, *out.mutable_global_origin_3d());
  }
  out.set_scope(static_cast<wire::MapReference::Scope>(in.scope));
  if (in.has_elevation) {
    out.set_has_elevation(*in.has_elevation);
  }
}
inline ::t4scene::MapData read(const wire::MapReference &in) {
  ::t4scene::MapData out;
  out.sha256 = in.sha256();
  if (in.has_map_id()) {
    out.map_id = in.map_id();
  }
  if (in.has_global_origin()) {
    out.global_origin = read(in.global_origin());
  }
  if (in.has_global_origin_3d()) {
    out.global_origin_3d = read(in.global_origin_3d());
  }
  out.scope = static_cast<::t4scene::MapScope>(in.scope());
  if (in.has_has_elevation()) {
    out.has_elevation = in.has_elevation();
  }
  return out;
}
inline void write(const ::t4scene::RouteSegment &in, wire::RouteSegment &out) {
  out.Clear();
  for (const auto &item : in.lane_ids)
    out.add_lane_ids(item);
  if (in.preferred_lane_id) {
    out.set_preferred_lane_id(*in.preferred_lane_id);
  }
}
inline ::t4scene::RouteSegment read(const wire::RouteSegment &in) {
  ::t4scene::RouteSegment out;
  for (const auto &item : in.lane_ids())
    out.lane_ids.push_back(item);
  if (in.has_preferred_lane_id()) {
    out.preferred_lane_id = in.preferred_lane_id();
  }
  return out;
}
inline void write(const ::t4scene::RouteData &in, wire::RouteData &out) {
  out.Clear();
  for (const auto &item : in.segments)
    write(item, *out.add_segments());
  if (in.timestamp_ns) {
    out.set_timestamp_ns(*in.timestamp_ns);
  }
}
inline ::t4scene::RouteData read(const wire::RouteData &in) {
  ::t4scene::RouteData out;
  for (const auto &item : in.segments())
    out.segments.push_back(read(item));
  if (in.has_timestamp_ns()) {
    out.timestamp_ns = in.timestamp_ns();
  }
  return out;
}
inline void write(const ::t4scene::RouteSequence &in,
                  wire::RouteSequence &out) {
  out.Clear();
  for (const auto &item : in.rows)
    write(item, *out.add_rows());
  write(in.indices, *out.mutable_indices());
}
inline ::t4scene::RouteSequence read(const wire::RouteSequence &in) {
  ::t4scene::RouteSequence out;
  for (const auto &item : in.rows())
    out.rows.push_back(read(item));
  require(in.has_indices(), "RouteSequence.indices is required");
  out.indices = read_array<int64_t>(in.indices());
  return out;
}
inline void write(const ::t4scene::TrafficLights &in,
                  wire::TrafficLights &out) {
  out.Clear();
  if (in.group_ids) {
    write(*in.group_ids, *out.mutable_group_ids());
  }
  if (in.element_offsets) {
    write(*in.element_offsets, *out.mutable_element_offsets());
  }
  if (in.element_colors) {
    write(*in.element_colors, *out.mutable_element_colors());
  }
  if (in.element_shapes) {
    write(*in.element_shapes, *out.mutable_element_shapes());
  }
  if (in.element_statuses) {
    write(*in.element_statuses, *out.mutable_element_statuses());
  }
  if (in.element_confidences) {
    write(*in.element_confidences, *out.mutable_element_confidences());
  }
  if (in.element_timestamps_ns) {
    write(*in.element_timestamps_ns, *out.mutable_element_timestamps_ns());
  }
  if (in.timestamp_ns) {
    out.set_timestamp_ns(*in.timestamp_ns);
  }
}
inline ::t4scene::TrafficLights read(const wire::TrafficLights &in) {
  ::t4scene::TrafficLights out;
  if (in.has_group_ids()) {
    out.group_ids = read_array<int64_t>(in.group_ids());
  }
  if (in.has_element_offsets()) {
    out.element_offsets = read_array<int64_t>(in.element_offsets());
  }
  if (in.has_element_colors()) {
    out.element_colors = read_array<int64_t>(in.element_colors());
  }
  if (in.has_element_shapes()) {
    out.element_shapes = read_array<int64_t>(in.element_shapes());
  }
  if (in.has_element_statuses()) {
    out.element_statuses = read_array<int64_t>(in.element_statuses());
  }
  if (in.has_element_confidences()) {
    out.element_confidences = read_array<double>(in.element_confidences());
  }
  if (in.has_element_timestamps_ns()) {
    out.element_timestamps_ns = read_array<int64_t>(in.element_timestamps_ns());
  }
  if (in.has_timestamp_ns()) {
    out.timestamp_ns = in.timestamp_ns();
  }
  return out;
}
inline void write(const ::t4scene::TrafficLightSequence &in,
                  wire::TrafficLightSequence &out) {
  out.Clear();
  write(in.values, *out.mutable_values());
  write(in.group_offsets, *out.mutable_group_offsets());
  write(in.available, *out.mutable_available());
  if (in.timestamps_ns) {
    write(*in.timestamps_ns, *out.mutable_timestamps_ns());
  }
}
inline ::t4scene::TrafficLightSequence
read(const wire::TrafficLightSequence &in) {
  ::t4scene::TrafficLightSequence out;
  require(in.has_values(), "TrafficLightSequence.values is required");
  out.values = read(in.values());
  require(in.has_group_offsets(),
          "TrafficLightSequence.group_offsets is required");
  out.group_offsets = read_array<int64_t>(in.group_offsets());
  require(in.has_available(), "TrafficLightSequence.available is required");
  out.available = read_array<bool>(in.available());
  if (in.has_timestamps_ns()) {
    out.timestamps_ns = read_array<int64_t>(in.timestamps_ns());
  }
  return out;
}
inline void write(const ::t4scene::Camera &in, wire::Camera &out) {
  out.Clear();
  out.set_name(in.name);
  if (in.image) {
    write(*in.image, *out.mutable_image());
  }
  if (in.camera2ego_rotation) {
    write(*in.camera2ego_rotation, *out.mutable_camera2ego_rotation());
  }
  if (in.camera2ego_translation) {
    write(*in.camera2ego_translation, *out.mutable_camera2ego_translation());
  }
  if (in.intrinsics) {
    write(*in.intrinsics, *out.mutable_intrinsics());
  }
  if (in.distortion) {
    write(*in.distortion, *out.mutable_distortion());
  }
  if (in.timestamp_ns) {
    out.set_timestamp_ns(*in.timestamp_ns);
  }
  if (in.annotations) {
    write(*in.annotations, *out.mutable_annotations());
  }
}
inline ::t4scene::Camera read(const wire::Camera &in) {
  ::t4scene::Camera out;
  out.name = in.name();
  if (in.has_image()) {
    out.image = read_array<uint8_t>(in.image());
  }
  if (in.has_camera2ego_rotation()) {
    out.camera2ego_rotation = read(in.camera2ego_rotation());
  }
  if (in.has_camera2ego_translation()) {
    out.camera2ego_translation = read(in.camera2ego_translation());
  }
  if (in.has_intrinsics()) {
    out.intrinsics = read(in.intrinsics());
  }
  if (in.has_distortion()) {
    out.distortion = read_array<double>(in.distortion());
  }
  if (in.has_timestamp_ns()) {
    out.timestamp_ns = in.timestamp_ns();
  }
  if (in.has_annotations()) {
    out.annotations = read(in.annotations());
  }
  return out;
}
inline void write(const ::t4scene::Cameras &in, wire::Cameras &out) {
  out.Clear();
  for (const auto &item : in.cameras)
    write(item, *out.add_cameras());
}
inline ::t4scene::Cameras read(const wire::Cameras &in) {
  ::t4scene::Cameras out;
  for (const auto &item : in.cameras())
    out.cameras.push_back(read(item));
  return out;
}
inline void write(const ::t4scene::Lidar &in, wire::Lidar &out) {
  out.Clear();
  if (in.lidar_pc) {
    write(*in.lidar_pc, *out.mutable_lidar_pc());
  }
  if (in.timestamp_ns) {
    out.set_timestamp_ns(*in.timestamp_ns);
  }
}
inline ::t4scene::Lidar read(const wire::Lidar &in) {
  ::t4scene::Lidar out;
  if (in.has_lidar_pc()) {
    out.lidar_pc = read_array<float>(in.lidar_pc());
  }
  if (in.has_timestamp_ns()) {
    out.timestamp_ns = in.timestamp_ns();
  }
  return out;
}
inline void write(const ::t4scene::PlanningOutput &in,
                  wire::PlanningOutput &out) {
  out.set_interval_ns(in.interval_ns);
  out.set_timestamp_ns(in.timestamp_ns);
  write(in.poses, *out.mutable_poses());
  if (in.scores)
    write(*in.scores, *out.mutable_scores());
  if (in.longitudinal_velocity_mps)
    write(*in.longitudinal_velocity_mps,
          *out.mutable_longitudinal_velocity_mps());
  if (in.acceleration_mps2)
    write(*in.acceleration_mps2, *out.mutable_acceleration_mps2());
  if (in.front_wheel_angle_rad)
    write(*in.front_wheel_angle_rad, *out.mutable_front_wheel_angle_rad());
  if (in.turn_indicator)
    out.set_turn_indicator(*in.turn_indicator);
}
inline ::t4scene::PlanningOutput read(const wire::PlanningOutput &in) {
  require(in.has_poses(), "plan poses must be present");
  ::t4scene::PlanningOutput out;
  out.interval_ns = in.interval_ns();
  require(in.has_timestamp_ns(), "output timestamp_ns must be present");
  out.timestamp_ns = in.timestamp_ns();
  out.poses = read_array<double>(in.poses());
  if (in.has_scores())
    out.scores = read_array<double>(in.scores());
  if (in.has_longitudinal_velocity_mps())
    out.longitudinal_velocity_mps =
        read_array<double>(in.longitudinal_velocity_mps());
  if (in.has_acceleration_mps2())
    out.acceleration_mps2 = read_array<double>(in.acceleration_mps2());
  if (in.has_front_wheel_angle_rad())
    out.front_wheel_angle_rad = read_array<double>(in.front_wheel_angle_rad());
  if (in.has_turn_indicator())
    out.turn_indicator = in.turn_indicator();
  return out;
}
template <class Record, class Wire>
inline void write_output_identity(const Record &in, Wire &out) {
  out.set_scene_id(in.scene_id);
  if (in.producer) {
    auto *producer = out.mutable_producer();
    producer->set_name(in.producer->name);
    if (in.producer->revision)
      producer->set_revision(*in.producer->revision);
  }
}
template <class Wire, class Record>
inline void read_output_identity(const Wire &in, Record &result) {
  result.scene_id = in.scene_id();
  if (in.has_producer()) {
    auto &producer = result.producer.emplace();
    producer.name = in.producer().name();
    if (in.producer().has_revision())
      producer.revision = in.producer().revision();
  }
}
inline void write(const ::t4scene::PerceptionOutputs &in,
                  wire::PerceptionOutputs &out) {
  write_output_identity(in.meta, *out.mutable_meta());
  write_source_vocabulary(in.meta, *out.mutable_meta());
  for (const auto &row : in.outputs)
    write(row, *out.add_outputs());
}
inline ::t4scene::PerceptionOutputs read(const wire::PerceptionOutputs &in) {
  require(in.has_meta(), "output meta is required");
  ::t4scene::PerceptionOutputs out;
  read_output_identity(in.meta(), out.meta);
  read_source_vocabulary(in.meta(), out.meta);
  for (const auto &row : in.outputs())
    out.outputs.push_back(read(row));
  return out;
}
inline void write(const ::t4scene::PlanningOutputs &in,
                  wire::PlanningOutputs &out) {
  write_output_identity(in.meta, *out.mutable_meta());
  for (const auto &row : in.outputs)
    write(row, *out.add_outputs());
}
inline ::t4scene::PlanningOutputs read(const wire::PlanningOutputs &in) {
  require(in.has_meta(), "output meta is required");
  ::t4scene::PlanningOutputs out;
  read_output_identity(in.meta(), out.meta);
  for (const auto &row : in.outputs())
    out.outputs.push_back(read(row));
  return out;
}
inline void write(const ::t4scene::T4Scene &in, wire::T4Scene &out,
                  const std::string *resource_key = nullptr) {
  out.Clear();
  write(in.scene_metadata, *out.mutable_scene_metadata());
  write(in.timestamps_ns, *out.mutable_timestamps_ns());
  out.set_current_index(in.current_index);
  if (in.frame_indices) {
    write(*in.frame_indices, *out.mutable_frame_indices());
  }
  if (in.ego) {
    write(*in.ego, *out.mutable_ego());
  }
  if (in.annotations) {
    write(*in.annotations, *out.mutable_annotations());
  }

  if (in.global_origin_3d) {
    write(*in.global_origin_3d, *out.mutable_global_origin_3d());
  }
  if (in.goal_poses_3d) {
    write(*in.goal_poses_3d, *out.mutable_goal_poses_3d());
  }
  if (in.start_poses_3d) {
    write(*in.start_poses_3d, *out.mutable_start_poses_3d());
  }
  if (in.map) {
    write(*in.map, *out.mutable_map(), resource_key);
  }
  if (in.routes) {
    write(*in.routes, *out.mutable_routes());
  }
  if (in.traffic_lights) {
    write(*in.traffic_lights, *out.mutable_traffic_lights());
  }
  if (in.cameras) {
    auto *sequence = out.mutable_cameras();
    for (const auto &item : *in.cameras) {
      auto *row = sequence->add_rows();
      if (item)
        write(*item, *row->mutable_value());
    }
  }
  if (in.lidar) {
    auto *sequence = out.mutable_lidar();
    for (const auto &item : *in.lidar) {
      auto *row = sequence->add_rows();
      if (item)
        write(*item, *row->mutable_value());
    }
  }
  if (in.model_data) {
    write(*in.model_data, *out.mutable_model_data());
  }
}
inline ::t4scene::T4Scene read(const wire::T4Scene &in) {
  ::t4scene::T4Scene out;
  require(in.has_scene_metadata(), "T4Scene.scene_metadata is required");
  out.scene_metadata = read(in.scene_metadata());
  require(in.has_timestamps_ns(), "T4Scene.timestamps_ns is required");
  out.timestamps_ns = read_array<int64_t>(in.timestamps_ns());
  out.current_index = in.current_index();
  if (in.has_frame_indices()) {
    out.frame_indices = read_array<int64_t>(in.frame_indices());
  }
  if (in.has_ego()) {
    out.ego = read(in.ego());
  }
  if (in.has_annotations()) {
    out.annotations = read(in.annotations());
  }

  if (in.has_global_origin_3d()) {
    out.global_origin_3d = read(in.global_origin_3d());
  }
  if (in.has_goal_poses_3d()) {
    out.goal_poses_3d = read_array<double>(in.goal_poses_3d());
  }
  if (in.has_start_poses_3d()) {
    out.start_poses_3d = read_array<double>(in.start_poses_3d());
  }
  if (in.has_map()) {
    out.map = read(in.map());
  }
  if (in.has_routes()) {
    out.routes = read(in.routes());
  }
  if (in.has_traffic_lights()) {
    out.traffic_lights = read(in.traffic_lights());
  }
  if (in.has_cameras()) {
    out.cameras.emplace();
    for (const auto &row : in.cameras().rows()) {
      if (row.has_value())
        out.cameras->emplace_back(read(row.value()));
      else
        out.cameras->emplace_back(std::nullopt);
    }
  }
  if (in.has_lidar()) {
    out.lidar.emplace();
    for (const auto &row : in.lidar().rows()) {
      if (row.has_value())
        out.lidar->emplace_back(read(row.value()));
      else
        out.lidar->emplace_back(std::nullopt);
    }
  }
  if (in.has_model_data()) {
    out.model_data = read(in.model_data());
  }
  return out;
}
} // namespace record_io

// Explicit snapshots. Every array is encoded/decoded once; decoded arrays own
// aligned, writable native storage independent of the Protobuf lifetime.
inline wire::PerceptionOutput
to_proto(const ::t4scene::PerceptionOutput &value) {
  value.validate();
  wire::PerceptionOutput out;
  record_io::write(value, out);
  return out;
}
inline ::t4scene::PerceptionOutput
from_proto(const wire::PerceptionOutput &message) {
  auto value = record_io::read(message);
  value.validate();
  return value;
}
inline wire::PlanningOutput to_proto(const ::t4scene::PlanningOutput &output) {
  output.validate();
  wire::PlanningOutput message;
  record_io::write(output, message);
  return message;
}
inline ::t4scene::PlanningOutput
from_proto(const wire::PlanningOutput &message) {
  auto output = record_io::read(message);
  output.validate();
  return output;
}
inline wire::PerceptionOutputs
to_proto(const ::t4scene::PerceptionOutputs &batch) {
  batch.validate();
  wire::PerceptionOutputs message;
  record_io::write(batch, message);
  return message;
}
inline ::t4scene::PerceptionOutputs
from_proto(const wire::PerceptionOutputs &message) {
  auto batch = record_io::read(message);
  batch.validate();
  return batch;
}
inline wire::ControlOutputs to_proto(const ::t4scene::ControlOutputs &batch) {
  batch.validate();
  wire::ControlOutputs message;
  record_io::write_output_identity(batch.meta, *message.mutable_meta());
  for (const auto &row : batch.outputs)
    record_io::write(row, *message.add_outputs());
  return message;
}
inline ::t4scene::ControlOutputs
from_proto(const wire::ControlOutputs &message) {
  if (!message.has_meta())
    throw std::invalid_argument("output meta is required");
  ::t4scene::ControlOutputs batch;
  record_io::read_output_identity(message.meta(), batch.meta);
  batch.outputs.reserve(message.outputs_size());
  for (const auto &row : message.outputs())
    batch.outputs.push_back(record_io::read(row));
  batch.validate();
  return batch;
}
inline wire::PlanningOutputs to_proto(const ::t4scene::PlanningOutputs &batch) {
  batch.validate();
  wire::PlanningOutputs message;
  record_io::write(batch, message);
  return message;
}
inline ::t4scene::PlanningOutputs
from_proto(const wire::PlanningOutputs &message) {
  auto batch = record_io::read(message);
  batch.validate();
  return batch;
}
inline wire::T4Scene to_proto(const ::t4scene::T4Scene &scene) {
  scene.validate();
  wire::T4Scene message;
  record_io::write(scene, message);
  return message;
}
inline ::t4scene::T4Scene from_proto(const wire::T4Scene &message) {
  auto scene = record_io::read(message);
  scene.validate();
  return scene;
}
} // namespace t4scene::protobuf
