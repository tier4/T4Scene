// Object geometry conversion adapted from TIER IV's t4scene-autoware-lab
// autoware/adapter/src/conversion.cpp (8aad884), Apache-2.0.
#include "observations.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <set>
#include <t4_scene/scene_ops.hpp>
namespace t4scene::ros2::generation {
int64_t measurement_time(const builtin_interfaces::msg::Time &t) {
  if (t.nanosec >= 1000000000)
    throw std::invalid_argument("invalid ROS nanoseconds");
  return int64_t(t.sec) * 1000000000 + t.nanosec;
}
namespace {
Eigen::Quaterniond quaternion(const geometry_msgs::msg::Quaternion &q) {
  return {q.w, q.x, q.y, q.z};
}
bool valid_orientation(const Eigen::Quaterniond &rotation) {
  return rotation.coeffs().allFinite() && std::abs(rotation.norm() - 1) <= 1e-3;
}
Eigen::Quaterniond read_orientation(const geometry_msgs::msg::Quaternion &q) {
  const auto rotation = quaternion(q);
  if (!valid_orientation(rotation))
    throw std::invalid_argument("invalid pose quaternion");
  return rotation.normalized();
}
template <class Vector> bool finite_xyz(const Vector &v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
template <class Msg, class Stamp>
Array<int64_t> timestamps(const std::vector<const Msg *> &rows, Stamp stamp) {
  Array<int64_t> times({rows.size()});
  std::vector<uint8_t> missing;
  for (size_t i = 0; i < rows.size(); ++i) {
    missing.push_back(!rows[i]);
    if (rows[i])
      times.set(i, stamp(*rows[i]));
  }
  if (std::find(missing.begin(), missing.end(), 1) != missing.end())
    times.set_mask(std::move(missing));
  return times;
}
template <class Msg>
Array<bool> availability(const std::vector<const Msg *> &rows) {
  Array<bool> result({rows.size()});
  for (size_t i = 0; i < rows.size(); ++i)
    result.set(i, rows[i] != nullptr);
  return result;
}
static int64_t public_label(uint8_t value) {
  using Label = PerceptionLabelV1;
  static constexpr std::array labels{
      Label::UNKNOWN, Label::CAR,           Label::TRUCK,
      Label::BUS,     Label::TRAILER,       Label::MOTORCYCLE,
      Label::BICYCLE, Label::PEDESTRIAN,    Label::ANIMAL,
      Label::HAZARD,  Label::OVER_DRIVABLE, Label::UNDER_DRIVABLE};
  return static_cast<int64_t>(value < labels.size() ? labels[value]
                                                    : Label::UNKNOWN);
}
static std::string uuid(const std::array<uint8_t, 16> &a) {
  static const char *hex = "0123456789abcdef";
  std::string s;
  s.reserve(36);
  for (size_t i = 0; i < a.size(); ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10)
      s += '-';
    s += hex[a[i] >> 4];
    s += hex[a[i] & 15];
  }
  return s;
}

std::optional<Array<double>> checked_ring(std::vector<Eigen::Vector2d> ring,
                                          bool projected) {
  ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
  if (ring.size() > 1 && ring.front() == ring.back())
    ring.pop_back();
  const auto n = ring.size();
  if (n < 3)
    return std::nullopt;

  auto point = [&](size_t i) -> scene_detail::Vertex {
    return {ring[i].x(), ring[i].y()};
  };
  const auto origin = point(0);
  auto previous = origin;
  long double twice_area = 0, extent = 0;
  for (size_t i = 1; i < n; ++i) {
    const auto current = point(i);
    twice_area += scene_detail::cross(origin, previous, current);
    if (projected)
      extent = std::max({extent, std::abs(current[0] - origin[0]),
                         std::abs(current[1] - origin[1])});
    previous = current;
  }
  // A nearly edge-on ring can acquire an area from double rounding alone.
  // Scale the area floor with the size and vertex count of the projected ring.
  if (projected &&
      (!std::isfinite(twice_area) ||
       std::abs(twice_area) <=
           std::numeric_limits<double>::epsilon() * n * extent * extent))
    return std::nullopt;
  if (twice_area < 0)
    std::reverse(ring.begin(), ring.end());

  Array<double> xy({n, 2});
  for (size_t i = 0; i < n; ++i) {
    xy.set(2 * i, ring[i].x());
    xy.set(2 * i + 1, ring[i].y());
  }
  try {
    scene_detail::check_ring(xy, 0, n);
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
  return xy;
}

void append_footprint(const geometry_msgs::msg::Polygon &footprint,
                      const Eigen::Matrix3d &rotation,
                      const Eigen::Vector3d &position,
                      std::vector<double> &vertices) {
  const auto &points = footprint.points;
  if (points.size() < 3)
    return;
  auto xyz = [](const auto &point) -> Eigen::Vector3d {
    return {point.x, point.y, point.z};
  };
  const Eigen::Vector3d origin = xyz(points.front());
  const Eigen::Vector2d translation(position.x(), position.y());
  Eigen::Vector3d previous_offset = Eigen::Vector3d::Zero();
  bool spans_projected_area = false;
  constexpr double projection_roundoff =
      8 * std::numeric_limits<double>::epsilon();
  const bool constant_z = std::all_of(points.begin(), points.end(),
      [&](const auto &point) { return point.z == points.front().z; });
  std::vector<Eigen::Vector2d> local_ring, scene_ring;
  local_ring.reserve(points.size());
  scene_ring.reserve(points.size());
  for (const auto &point : points) {
    if (!finite_xyz(point))
      return;
    const auto local = xyz(point);
    if (!spans_projected_area) {
      const Eigen::Vector3d offset = local - origin;
      const Eigen::Vector3d normal = previous_offset.cross(offset);
      // Reject edge-on projections before translation can round them into polygons.
      spans_projected_area =
          std::abs(rotation.row(2).dot(normal)) >
          projection_roundoff * normal.norm();
      previous_offset = offset;
    }
    const Eigen::Vector2d projected = rotation.topRows<2>() * local;
    local_ring.push_back(constant_z ? Eigen::Vector2d(point.x, point.y)
                                    : projected);
    scene_ring.emplace_back(projected + translation);
  }
  if (!spans_projected_area)
    return;

  // Check before map translation can round away a contact between edges.
  // Constant-height footprints can use their original XY coordinates.
  if (!checked_ring(std::move(local_ring), false))
    return;
  if (auto xy = checked_ring(std::move(scene_ring), true))
    vertices.insert(vertices.end(), xy->data(), xy->data() + xy->size());
}

template <class G>
void group(
    const std::vector<const autoware_perception_msgs::msg::TrackedObject *> &os,
    G *g, const BoxExpansion &expansion, const Eigen::Isometry3d *frame,
    std::vector<double> &label_scores, std::vector<double> &existence_scores,
    std::vector<TrackPosition> *raw_box_positions) {
  const uint64_t n = os.size();
  auto allocate = [](auto &column, std::vector<uint64_t> shape) {
    return column.emplace(std::move(shape)).mutable_data();
  };
  auto *positions = allocate(g->positions, {n, 3});
  auto *orientations = allocate(g->orientations, {n, 4});
  auto *headings = allocate(g->headings, {n});
  auto *velocities = allocate(g->velocities, {n, 2});
  auto *accelerations = allocate(g->accelerations, {n, 2});
  auto *labels = allocate(g->labels, {n});
  auto *shape_values = [&] {
    if constexpr (std::is_same_v<G, PolygonObjects>)
      return allocate(g->heights, {n});
    else
      return allocate(g->dimensions, {n, 3});
  }();
  auto &track_ids = g->track_ids.emplace();
  track_ids.reserve(n);

  std::vector<double> vertices;
  std::vector<int64_t> offsets;
  if constexpr (std::is_same_v<G, PolygonObjects>) {
    offsets.reserve(n + 1);
    offsets.push_back(0);
  }

  std::vector<uint8_t> unknown_heading, unknown_orientation, unknown_dimensions;
  std::vector<uint8_t> unknown_velocity, unknown_acceleration, missing_label;
  auto mark_missing = [](std::vector<uint8_t> &mask, size_t size, size_t first,
                         size_t count) {
    if (mask.empty())
      mask.resize(size);
    std::fill_n(mask.data() + first, count, uint8_t{1});
  };
  for (size_t i = 0; i < n; ++i) {
    const auto *o = os[i];
    const auto &k = o->kinematics;
    const auto &pose = k.pose_with_covariance.pose;
    const auto reported_rotation = quaternion(pose.orientation);
    const bool has_rotation = valid_orientation(reported_rotation);
    if (!has_rotation) {
      mark_missing(unknown_heading, n, i, 1);
      mark_missing(unknown_orientation, 4 * n, 4 * i, 4);
    }
    const auto &dim = o->shape.dimensions;
    Eigen::Vector3d position(pose.position.x, pose.position.y, pose.position.z);
    uint8_t label = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (const auto &c : o->classification)
      if (std::isfinite(c.probability) && c.probability > best) {
        best = c.probability;
        label = c.label;
      }
    const auto local = has_rotation ? reported_rotation.normalized()
                                    : Eigen::Quaterniond::Identity();
    double added_width = 0, added_front = 0;
    if constexpr (std::is_same_v<G, BoxObjects>) {
      if (const auto it = expansion.find(label);
          it != expansion.end() && std::isfinite(best)) {
        added_width = it->second.first;
        if (has_rotation && k.orientation_availability != k.UNAVAILABLE) {
          added_front = it->second.second;
          const double yaw = std::atan2(
              2 * (local.w() * local.z() + local.x() * local.y()),
              1 - 2 * (local.y() * local.y() + local.z() * local.z()));
          const bool reverse = k.orientation_availability == k.SIGN_UNKNOWN &&
                               k.twist_with_covariance.twist.linear.x < -0.5;
          if (added_front != 0 && raw_box_positions && raw_box_positions->empty()) {
            raw_box_positions->reserve(n);
            for (const auto *box : os) {
              const auto &p = box->kinematics.pose_with_covariance.pose.position;
              raw_box_positions->push_back({p.x, p.y});
            }
          }
          const double shift = (reverse ? -0.5 : 0.5) * added_front;
          position.x() += shift * std::cos(yaw);
          position.y() += shift * std::sin(yaw);
        }
      }
    }
    if (frame)
      position = *frame * position;
    Eigen::Map<Eigen::Vector3d>(positions + 3 * i) = position;
    const Eigen::Quaterniond unit =
        frame ? Eigen::Quaterniond(frame->linear()) * local : local;
    const auto rotation = unit.toRotationMatrix();
    orientations[4 * i] = unit.x();
    orientations[4 * i + 1] = unit.y();
    orientations[4 * i + 2] = unit.z();
    orientations[4 * i + 3] = unit.w();
    headings[i] = std::atan2(rotation(1, 0), rotation(0, 0));
    auto write_motion = [&](const auto &linear, double *values,
                            std::vector<uint8_t> &missing) {
      if (has_rotation && finite_xyz(linear)) {
        const Eigen::Vector2d xy =
            rotation.topRows<2>() * Eigen::Vector3d(linear.x, linear.y, linear.z);
        if (xy.allFinite()) {
          values[2 * i] = xy.x();
          values[2 * i + 1] = xy.y();
          return;
        }
      }
      // Missing motion retains its zero-initialized values.
      mark_missing(missing, 2 * n, 2 * i, 2);
    };
    write_motion(k.twist_with_covariance.twist.linear, velocities,
                 unknown_velocity);
    write_motion(k.acceleration_with_covariance.accel.linear, accelerations,
                 unknown_acceleration);
    if (!std::isfinite(best))
      mark_missing(missing_label, n, i, 1);
    labels[i] = public_label(label);
    // A score for an unmapped source class does not quantify the fallback ID.
    label_scores.push_back(
        label != 0 &&
                labels[i] == static_cast<int64_t>(PerceptionLabelV1::UNKNOWN)
            ? std::numeric_limits<double>::quiet_NaN()
            : best);
    existence_scores.push_back(o->existence_probability);
    track_ids.emplace_back(uuid(o->object_id.uuid));
    if constexpr (std::is_same_v<G, PolygonObjects>) {
      shape_values[i] = dim.z;
      if (has_rotation)
        append_footprint(o->shape.footprint, rotation, position, vertices);
      offsets.push_back(vertices.size() / 2);
    } else {
      shape_values[3 * i] = dim.y + added_width;
      shape_values[3 * i + 1] = dim.x + added_front;
      shape_values[3 * i + 2] = dim.z;
      if constexpr (std::is_same_v<G, CylinderObjects>) {
        for (size_t axis = 0; axis < 3; ++axis) {
          const size_t index = 3 * i + axis;
          if (!std::isfinite(shape_values[index])) {
            shape_values[index] = 0.0;
            mark_missing(unknown_dimensions, 3 * n, index, 1);
          }
        }
      }
    }
  }
  auto apply_mask = [](auto &field, std::vector<uint8_t> &mask) {
    if (!mask.empty())
      field->set_mask(std::move(mask));
  };
  apply_mask(g->labels, missing_label);
  apply_mask(g->headings, unknown_heading);
  apply_mask(g->orientations, unknown_orientation);
  apply_mask(g->velocities, unknown_velocity);
  apply_mask(g->accelerations, unknown_acceleration);
  if constexpr (std::is_same_v<G, CylinderObjects>)
    apply_mask(g->dimensions, unknown_dimensions);
  if constexpr (std::is_same_v<G, PolygonObjects>) {
    const auto vertex_count = vertices.size() / 2;
    g->vertices =
        Array<double>::from_values(std::move(vertices), {vertex_count, 2});
    auto *available = allocate(g->footprint_available, {n});
    for (size_t i = 0; i < n; ++i)
      available[i] = offsets[i + 1] > offsets[i];
    g->offsets = Array<int64_t>::from_values(std::move(offsets), {n + 1});
  }
}

using TrackedObject = autoware_perception_msgs::msg::TrackedObject;

bool same_track_entry(const TrackedObject &a, const TrackedObject &b) {
  if (a == b)
    return true;
  if (a.kinematics.pose_with_covariance.pose.position !=
      b.kinematics.pose_with_covariance.pose.position)
    return false;
  // ROS field equality considers even identical NaN payloads unequal. Compare
  // the serialized fields with zero-initialized CDR padding for exact copies.
  static const rclcpp::Serialization<TrackedObject> serializer;
  const auto encode = [&](const TrackedObject &object) {
    rclcpp::SerializedMessage bytes(sizeof(TrackedObject));
    const auto capacity = bytes.capacity();
    std::fill_n(bytes.get_rcl_serialized_message().buffer, capacity, 0);
    serializer.serialize_message(&object, &bytes);
    // Variable-length classifications and footprints may grow the buffer.
    if (bytes.capacity() > capacity) {
      std::fill_n(bytes.get_rcl_serialized_message().buffer, bytes.capacity(), 0);
      serializer.serialize_message(&object, &bytes);
    }
    return bytes;
  };
  const auto left = encode(a);
  const auto right = encode(b);
  const auto *data = left.get_rcl_serialized_message().buffer;
  return left.size() == right.size() &&
         std::equal(data, data + left.size(),
                    right.get_rcl_serialized_message().buffer);
}

void check_tracked_object(const TrackedObject &object) {
  const auto &shape = object.shape;
  const auto &position = object.kinematics.pose_with_covariance.pose.position;
  if (shape.type > shape.POLYGON)
    throw std::invalid_argument("unknown tracked object shape");
  const auto &dimensions = shape.dimensions;
  const bool finite_dimensions =
      shape.type == shape.CYLINDER ||
      (std::isfinite(dimensions.z) &&
       (shape.type == shape.POLYGON ||
        (std::isfinite(dimensions.x) && std::isfinite(dimensions.y))));
  if (!finite_xyz(position) || !finite_dimensions)
    throw std::invalid_argument(
        "nonfinite tracked object position or dimensions");
}

const TrackedObject *
closest_track(const TrackedObject *first,
              const std::vector<const TrackedObject *> &others,
              const TrackPosition &previous) {
  const auto distance = [&](const TrackedObject &object) {
    const auto &p = object.kinematics.pose_with_covariance.pose.position;
    return std::hypot(p.x - previous[0], p.y - previous[1]);
  };
  const TrackedObject *best = first;
  double best_distance = distance(*best);
  bool tied = false;
  for (const auto *other : others) {
    const double d = distance(*other);
    if (d < best_distance) {
      best = other;
      best_distance = d;
      tied = false;
    } else if (d == best_distance && !same_track_entry(*other, *best)) {
      tied = true;
    }
  }
  return tied ? nullptr : best;
}

template <class G, class T>
Array<T> pack_column(const std::vector<const G *> &groups,
                     std::optional<Array<T>> G::*member,
                     std::vector<uint64_t> shape) {
  Array<T> result(std::move(shape));
  auto *data = result.mutable_data();
  std::vector<uint8_t> mask;
  size_t first = 0;
  for (const auto *group : groups) {
    const auto &source = (group->*member).value();
    std::copy_n(source.data(), source.size(), data + first);
    if (source.has_mask()) {
      if (mask.empty())
        mask.resize(result.size());
      for (size_t i = 0; i < source.size(); ++i)
        mask[first + i] = source.masked(i);
    }
    first += source.size();
  }
  if (!mask.empty())
    result.set_mask(std::move(mask));
  return result;
}

int64_t add_count(int64_t total, uint64_t count) {
  if (count > uint64_t(std::numeric_limits<int64_t>::max() - total))
    throw std::overflow_error("too many annotation records in one Scene");
  return total + int64_t(count);
}

template <class G>
void pack_groups(const std::vector<const PerceptionOutput *> &rows,
                 std::optional<G> &values,
                 std::optional<Detections<G>> PerceptionOutput::*member,
                 std::optional<Array<int64_t>> &bounds) {
  std::vector<const G *> groups;
  groups.reserve(rows.size());
  std::vector<int64_t> offsets(rows.size() + 1);
  for (size_t i = 0; i < rows.size(); ++i) {
    offsets[i + 1] = offsets[i];
    if (rows[i] && (rows[i]->*member)) {
      const auto &group = (rows[i]->*member)->objects;
      groups.push_back(&group);
      offsets[i + 1] = add_count(offsets[i], group.positions->shape()[0]);
    }
  }
  if (groups.empty())
    return;

  const auto n = uint64_t(offsets.back());
  bounds = Array<int64_t>::from_values(std::move(offsets), {rows.size() + 1});
  auto &out = values.emplace();
  out.positions = pack_column(groups, &G::positions, {n, 3});
  out.headings = pack_column(groups, &G::headings, {n});
  out.velocities = pack_column(groups, &G::velocities, {n, 2});
  out.accelerations = pack_column(groups, &G::accelerations, {n, 2});
  out.labels = pack_column(groups, &G::labels, {n});
  out.orientations = pack_column(groups, &G::orientations, {n, 4});
  auto &ids = out.track_ids.emplace();
  ids.reserve(n);
  for (const auto *group : groups)
    ids.insert(ids.end(), group->track_ids->begin(), group->track_ids->end());
  if constexpr (std::is_same_v<G, PolygonObjects>) {
    out.heights = pack_column(groups, &G::heights, {n});
    auto *vertex_offsets =
        out.offsets.emplace(std::vector<uint64_t>{n + 1}).mutable_data();
    size_t next = 1;
    int64_t vertex_count = 0;
    for (const auto *group : groups) {
      const auto &local = *group->offsets;
      const auto end = add_count(vertex_count, group->vertices->shape()[0]);
      for (size_t i = 1; i < local.size(); ++i)
        vertex_offsets[next++] = vertex_count + local.data()[i];
      vertex_count = end;
    }
    out.vertices =
        pack_column(groups, &G::vertices, {uint64_t(vertex_count), 2});
    out.footprint_available = pack_column(groups, &G::footprint_available, {n});
  } else
    out.dimensions = pack_column(groups, &G::dimensions, {n, 3});
}

// Cached observations may be reused across windows. A returned Scene owns
// independently editable columns, even when the same observation fills two
// rows.
template <class T> void detach(std::optional<Array<T>> &column) {
  if (column)
    column = column->clone();
}
template <class G> void detach_group(std::optional<Detections<G>> &group) {
  if (!group)
    return;
  detach(group->label_probabilities);
  detach(group->existence_probabilities);
  detach(group->objects.positions);
  detach(group->objects.orientations);
  detach(group->objects.headings);
  detach(group->objects.labels);
  detach(group->objects.velocities);
  detach(group->objects.accelerations);
  if constexpr (std::is_same_v<G, PolygonObjects>) {
    detach(group->objects.vertices);
    detach(group->objects.offsets);
    detach(group->objects.heights);
    detach(group->objects.footprint_available);
  } else
    detach(group->objects.dimensions);
}
Array<double> probabilities(std::vector<double> values) {
  const auto count = values.size();
  std::vector<uint8_t> mask(count);
  for (size_t i = 0; i < count; ++i) {
    if (!(values[i] >= 0 && values[i] <= 1)) {
      values[i] = 0;
      mask[i] = 1;
    }
  }
  auto result = Array<double>::from_values(std::move(values), {count});
  if (std::find(mask.begin(), mask.end(), 1) != mask.end())
    result.set_mask(std::move(mask));
  return result;
}
} // namespace

void check_observation(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg) {
  for (const auto &group : msg.traffic_light_groups)
    for (const auto &element : group.elements)
      if (element.color > element.WHITE || element.shape > element.CROSS ||
          element.status > element.FLASHING ||
          !(element.confidence >= 0 && element.confidence <= 1))
        throw std::invalid_argument("invalid traffic light element");
}

namespace {
PerceptionOutput
perception_in_frame(const autoware_perception_msgs::msg::TrackedObjects &msg,
                     const BoxExpansion &expansion,
                     const Eigen::Isometry3d *frame,
                     const PreviousTrackPosition &previous_position = {},
                     std::vector<TrackPosition> *raw_box_positions = nullptr) {
  PerceptionOutput output;
  output.timestamp_ns = measurement_time(msg.header.stamp);
  struct Track {
    size_t index;
    std::vector<const TrackedObject *> conflicts{};
  };
  std::map<std::array<uint8_t, 16>, Track> tracks;
  std::vector<const TrackedObject *> selected;
  selected.reserve(msg.objects.size());
  for (const auto &object : msg.objects) {
    check_tracked_object(object);
    auto [it, inserted] =
        tracks.try_emplace(object.object_id.uuid, Track{selected.size()});
    if (inserted) {
      selected.push_back(&object);
    } else {
      if (!previous_position)
        throw std::invalid_argument("duplicate tracked object ID");
      if (!same_track_entry(object, *selected[it->second.index]))
        it->second.conflicts.push_back(&object);
    }
  }
  for (const auto &[id, track] : tracks) {
    auto &object = selected[track.index];
    if (!track.conflicts.empty()) {
      const auto previous = previous_position(uuid(id));
      object = previous ? closest_track(object, track.conflicts, *previous)
                        : nullptr;
    }
  }

  std::array<std::vector<const TrackedObject *>, 3> groups;
  for (const auto *object : selected)
    if (object)
      groups[object->shape.type].push_back(object);
  auto emit = [&](size_t k, auto &field) {
    if (groups[k].empty())
      return;
    auto &detected = field.emplace();
    std::vector<double> labels, existence;
    group(groups[k], &detected.objects, expansion, frame, labels, existence,
          raw_box_positions);
    detected.label_probabilities = probabilities(std::move(labels));
    detected.existence_probabilities = probabilities(std::move(existence));
  };
  emit(0, output.boxes);
  emit(1, output.cylinders);
  emit(2, output.polygons);
  return output;
}
} // namespace

std::optional<TrackPosition> BufferedTracks::raw_position(const std::string &id) const {
  const auto find = [&](const auto &group, bool box) -> std::optional<TrackPosition> {
    if (!group)
      return {};
    const auto &objects = group->objects;
    const auto &ids = *objects.track_ids;
    const auto it = std::find(ids.begin(), ids.end(), id);
    if (it == ids.end())
      return {};
    const auto i = static_cast<size_t>(it - ids.begin());
    if (box && !raw_box_positions.empty())
      return raw_box_positions[i];
    const auto *p = objects.positions->data() + 3 * i;
    return TrackPosition{p[0], p[1]};
  };
  if (auto p = find(output.boxes, true))
    return p;
  if (auto p = find(output.cylinders, false))
    return p;
  return find(output.polygons, false);
}

void validate_box_expansion(const BoxExpansion &expansion) {
  for (const auto &entry : expansion) {
    const auto [width, front] = entry.second;
    if (!std::isfinite(width) || width < 0 || !std::isfinite(front) ||
        front < 0)
      throw std::invalid_argument(
          "box expansion must be finite and non-negative");
  }
}

PerceptionOutput
read_perception(const autoware_perception_msgs::msg::TrackedObjects &msg,
                 const BoxExpansion &expansion,
                 const PreviousTrackPosition &previous_position,
                 std::vector<TrackPosition> *raw_box_positions) {
  return perception_in_frame(msg, expansion, nullptr, previous_position,
                              raw_box_positions);
}

PerceptionOutput convert_perception_output(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    const BoxExpansion &expansion,
    const std::optional<Transform3D> &transform) {
  validate_box_expansion(expansion);
  if (!transform)
    return read_perception(msg, expansion);
  const Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> matrix(
      transform->data());
  Eigen::Isometry3d frame(matrix);
  if (!matrix.allFinite() ||
      !matrix.row(3).isApprox(Eigen::RowVector4d(0, 0, 0, 1)) ||
      !frame.linear().isUnitary(1e-6) || frame.linear().determinant() < 0)
    throw std::invalid_argument("scene_from_message must be a rigid transform");
  return perception_in_frame(msg, expansion, &frame);
}

Objects convert_tracked_objects(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    const BoxExpansion &expansion,
    const std::optional<Transform3D> &transform) {
  return convert_perception_output(msg, expansion, transform).as_objects({});
}

void pack_tracks(T4Scene &scene,
                 const std::vector<const PerceptionOutput *> &rows,
                 bool include_annotations, bool current_only,
                 PerceptionOutputs *outputs) {
  const bool observed = std::any_of(
      rows.begin(), rows.end(), [](const auto *row) { return row != nullptr; });
  if (outputs) {
    const size_t first = current_only ? scene.current_index : 0;
    const size_t stop = current_only ? first + 1 : rows.size();
    std::set<int64_t> emitted;
    for (size_t i = first; i < stop; ++i) {
      if (!rows[i] || !emitted.insert(rows[i]->timestamp_ns).second)
        continue;
      auto &out = outputs->outputs.emplace_back(*rows[i]);
      detach_group(out.boxes);
      detach_group(out.cylinders);
      detach_group(out.polygons);
    }
  }
  if (!include_annotations)
    return;
  auto &batch = scene.annotations.emplace();
  batch.available = availability(rows);
  batch.timestamps_ns =
      timestamps(rows, [](const auto &row) { return row.timestamp_ns; });
  pack_groups(rows, batch.values.boxes, &PerceptionOutput::boxes,
              batch.box_offsets);
  pack_groups(rows, batch.values.cylinders, &PerceptionOutput::cylinders,
              batch.cylinder_offsets);
  pack_groups(rows, batch.values.polygons, &PerceptionOutput::polygons,
              batch.polygon_offsets);
  auto &source = scene.scene_metadata.object_annotation_source;
  if (observed && source == ObjectAnnotationSource::Unspecified)
    source = ObjectAnnotationSource::Online;
}
void pack(
    T4Scene &scene,
    const std::vector<
        const autoware_perception_msgs::msg::TrafficLightGroupArray *> &rows) {
  std::vector<std::vector<
      const autoware_perception_msgs::msg::TrafficLightGroupArray *>>
      lists(rows.size());
  for (size_t i = 0; i < rows.size(); ++i)
    if (rows[i])
      lists[i].push_back(rows[i]);
  pack(scene, lists);
}
void pack(
    T4Scene &scene,
    const std::vector<std::vector<
        const autoware_perception_msgs::msg::TrafficLightGroupArray *>> &rows) {
  // The newest message gives the row its batch time.
  std::vector<const autoware_perception_msgs::msg::TrafficLightGroupArray *>
      newest;
  for (const auto &row : rows)
    newest.push_back(row.empty() ? nullptr : row.front());
  auto &batch = scene.traffic_lights.emplace();
  batch.available = availability(newest);
  batch.timestamps_ns = timestamps(
      newest, [](const auto &m) { return measurement_time(m.stamp); });
  std::vector<int64_t> groups{0}, ids, offsets{0}, colors, shapes, statuses,
      times;
  std::vector<double> confidences;
  for (const auto &row : rows) {
    const size_t first = ids.size();
    for (const auto *m : row) {
      // Skip a group that a newer message of this row already gave.
      const size_t newer = ids.size();
      for (const auto &g : m->traffic_light_groups) {
        if (std::find(ids.begin() + first, ids.begin() + newer,
                      g.traffic_light_group_id) != ids.begin() + newer)
          continue;
        ids.push_back(g.traffic_light_group_id);
        for (const auto &e : g.elements) {
          colors.push_back(e.color);
          shapes.push_back(e.shape);
          statuses.push_back(e.status);
          confidences.push_back(e.confidence);
          times.push_back(measurement_time(m->stamp));
        }
        offsets.push_back(colors.size());
      }
    }
    groups.push_back(ids.size());
  }
  auto column = [](auto &v) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    const size_t n = v.size();
    return Array<T>::from_values(std::move(v), {n});
  };
  batch.group_offsets = column(groups);
  auto &v = batch.values;
  v.group_ids = column(ids);
  v.element_offsets = column(offsets);
  v.element_colors = column(colors);
  v.element_shapes = column(shapes);
  v.element_statuses = column(statuses);
  v.element_confidences = column(confidences);
  v.element_timestamps_ns = column(times);
}
void pack(
    T4Scene &scene,
    const std::vector<const autoware_vehicle_msgs::msg::TurnIndicatorsReport *>
        &rows) {
  auto &ego = *scene.ego;
  ego.turn_indicator_timestamps_ns =
      timestamps(rows, [](const auto &m) { return measurement_time(m.stamp); });
  auto &ind = ego.turn_indicators.emplace(std::vector<uint64_t>{rows.size()});
  std::vector<uint8_t> missing;
  for (size_t i = 0; i < rows.size(); ++i) {
    missing.push_back(!rows[i]);
    if (rows[i]) {
      if (rows[i]->report > 3)
        throw std::invalid_argument("invalid ROS turn indicator");
      ind.set(i, rows[i]->report);
      ego.available->set(i, true);
    }
  }
  ind.set_mask(std::move(missing));
}
RouteObservation
read_route(const autoware_planning_msgs::msg::LaneletRoute &msg) {
  RouteObservation result;
  result.route.timestamp_ns = measurement_time(msg.header.stamp);
  for (const auto &s : msg.segments) {
    RouteSegment segment;
    const auto &preferred = s.preferred_primitive;
    bool preferred_area_present = false;
    for (const auto &primitive : s.primitives) {
      if (primitive.primitive_type == "area") {
        preferred_area_present |= primitive.id == preferred.id;
        continue;
      }
      if (!primitive.primitive_type.empty() && primitive.primitive_type != "lane")
        throw std::invalid_argument("unsupported route primitive type");
      segment.lane_ids.push_back(primitive.id);
    }
    if (segment.lane_ids.empty() && preferred.primitive_type == "area" &&
        preferred_area_present)
      continue;
    if (!preferred.primitive_type.empty() && preferred.primitive_type != "lane")
      throw std::invalid_argument("preferred route primitive must be a lane");
    if (std::find(segment.lane_ids.begin(), segment.lane_ids.end(),
                  preferred.id) == segment.lane_ids.end())
      throw std::invalid_argument("preferred lane must belong to its segment");
    segment.preferred_lane_id = preferred.id;
    result.route.segments.push_back(std::move(segment));
  }
  auto goal = Eigen::Matrix4d::Identity().eval();
  const auto &position = msg.goal_pose.position;
  if (!finite_xyz(position))
    throw std::invalid_argument("nonfinite route goal position");
  goal.topLeftCorner<3, 3>() =
      read_orientation(msg.goal_pose.orientation).toRotationMatrix();
  goal.topRightCorner<3, 1>() =
      Eigen::Vector3d(position.x, position.y, position.z);
  for (size_t k = 0; k < 16; ++k)
    result.goal[k] = goal(k / 4, k % 4);
  // A planner can leave the start pose unset; that must not reject the route.
  const auto &origin = msg.start_pose.position;
  const auto heading = quaternion(msg.start_pose.orientation);
  if (finite_xyz(origin) && valid_orientation(heading)) {
    auto start = Eigen::Matrix4d::Identity().eval();
    start.topLeftCorner<3, 3>() = heading.normalized().toRotationMatrix();
    start.topRightCorner<3, 1>() =
        Eigen::Vector3d(origin.x, origin.y, origin.z);
    auto &pose = result.start.emplace();
    for (size_t k = 0; k < 16; ++k)
      pose[k] = start(k / 4, k % 4);
  }
  return result;
}

void pack(T4Scene &scene, const std::vector<const RouteObservation *> &rows) {
  auto &routes = scene.routes.emplace();
  routes.indices = Array<int64_t>({rows.size()});
  auto &goals =
      scene.goal_poses_3d.emplace(std::vector<uint64_t>{rows.size(), 4, 4});
  Array<double> starts(std::vector<uint64_t>{rows.size(), 4, 4});
  std::map<const RouteObservation *, int64_t> indices;
  std::vector<uint8_t> missing, missing_start;
  bool any_start = false;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto *observation = rows[i];
    missing.insert(missing.end(), 16, !observation);
    const bool has_start = observation && observation->start;
    missing_start.insert(missing_start.end(), 16, !has_start);
    any_start |= has_start;
    if (has_start)
      for (size_t k = 0; k < 16; ++k)
        starts.set(i * 16 + k, (*observation->start)[k]);
    if (!observation) {
      routes.indices.set(i, -1);
      continue;
    }
    auto [it, inserted] = indices.emplace(observation, routes.rows.size());
    if (inserted)
      routes.rows.push_back(observation->route);
    routes.indices.set(i, it->second);
    for (size_t k = 0; k < 16; ++k)
      goals.set(i * 16 + k, observation->goal[k]);
  }
  goals.set_mask(std::move(missing));
  if (any_start) {
    starts.set_mask(std::move(missing_start));
    scene.start_poses_3d = std::move(starts);
  }
}
} // namespace t4scene::ros2::generation
