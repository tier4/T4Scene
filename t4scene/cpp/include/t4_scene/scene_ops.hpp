#pragma once
#include <t4_scene/perception_labels_v1.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <t4_scene/scene_types.hpp>

namespace t4scene {
namespace scene_detail {
inline void require(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}
template <typename T>
void shape(const Array<T> &array, const std::vector<uint64_t> &expected) {
  require(array.shape() == expected,
          "array shape does not match field contract");
}
template <typename T> void known(const Array<T> &array) {
  for (std::size_t i = 0; i < array.size(); ++i)
    require(!array.masked(i),
            "index/availability array contains missing values");
}
template <typename T>
void check_column(const std::optional<Array<T>> &array, std::size_t rows,
                  std::initializer_list<uint64_t> tail = {}) {
  if (!array)
    return;
  std::vector<uint64_t> expected{rows};
  expected.insert(expected.end(), tail);
  shape(*array, expected);
}
template <typename T>
std::optional<Array<T>> cut(const std::optional<Array<T>> &array,
                            std::size_t first, std::size_t count) {
  return array ? std::optional<Array<T>>(array->slice_rows(first, count))
               : std::nullopt;
}
template <typename T>
std::optional<Array<T>> row(const std::optional<Array<T>> &array,
                            std::size_t index) {
  if (!array)
    return std::nullopt;
  auto result = array->row(index);
  if (result.has_mask()) {
    for (std::size_t i = 0; i < result.size(); ++i)
      if (!result.masked(i))
        return result;
    return std::nullopt;
  }
  return result;
}
template <typename T>
std::optional<T> scalar(const std::optional<Array<T>> &array,
                        std::size_t index) {
  return array ? array->get(index) : std::nullopt;
}
inline void offsets(const Array<int64_t> &array, std::size_t rows,
                    std::size_t total) {
  require(rows < std::numeric_limits<std::size_t>::max(),
          "offset count overflow");
  shape(array, {rows + 1});
  known(array);
  require(array.at(0) == 0, "offsets must start at zero");
  for (std::size_t i = 0; i < rows; ++i)
    require(array.at(i) <= array.at(i + 1), "offsets must be monotone");
  require(array.at(rows) >= 0 && static_cast<uint64_t>(array.at(rows)) == total,
          "offsets must span the packed rows");
}
inline Array<int64_t> rebase(const Array<int64_t> &array, std::size_t first,
                             std::size_t count) {
  auto out = array.slice_rows(first, count + 1).clone();
  const auto base = out.at(0);
  auto *data = out.mutable_data();
  for (std::size_t i = 0; i < out.size(); ++i) {
    require(base >= 0 && data[i] >= base, "invalid packed offsets");
    data[i] -= base;
  }
  return out;
}
inline void missing_ranges(const Array<bool> &available,
                           const Array<int64_t> &boundaries) {
  for (std::size_t i = 0; i < available.size(); ++i)
    require(available.at(i) || boundaries.at(i) == boundaries.at(i + 1),
            "unavailable observation must have zero packed rows");
}
inline void check_columns(const EgoSequence &value, std::size_t count) {
  check_column(value.available, count, {});
  check_column(value.tire_steering_angles, count, {});
  check_column(value.steering_wheel_angles, count, {});
  check_column(value.turn_indicators, count, {});
  check_column(value.poses_3d, count, {4, 4});
  check_column(value.odometry_timestamps_ns, count, {});
  check_column(value.acceleration_timestamps_ns, count, {});
  check_column(value.tire_steering_timestamps_ns, count, {});
  check_column(value.steering_wheel_timestamps_ns, count, {});
  check_column(value.turn_indicator_timestamps_ns, count, {});
  check_column(value.velocities_3d, count, {3});
  check_column(value.accelerations_3d, count, {3});
  check_column(value.angular_velocities_3d, count, {3});
  check_column(value.position_covariances_3d, count, {3, 3});
}
inline EgoSequence cut_columns(const EgoSequence &value, std::size_t first,
                               std::size_t count) {
  auto out = value;
  out.available = cut(value.available, first, count);
  out.tire_steering_angles = cut(value.tire_steering_angles, first, count);
  out.steering_wheel_angles = cut(value.steering_wheel_angles, first, count);
  out.turn_indicators = cut(value.turn_indicators, first, count);
  out.poses_3d = cut(value.poses_3d, first, count);
  out.odometry_timestamps_ns = cut(value.odometry_timestamps_ns, first, count);
  out.acceleration_timestamps_ns =
      cut(value.acceleration_timestamps_ns, first, count);
  out.tire_steering_timestamps_ns =
      cut(value.tire_steering_timestamps_ns, first, count);
  out.steering_wheel_timestamps_ns =
      cut(value.steering_wheel_timestamps_ns, first, count);
  out.turn_indicator_timestamps_ns =
      cut(value.turn_indicator_timestamps_ns, first, count);
  out.velocities_3d = cut(value.velocities_3d, first, count);
  out.accelerations_3d = cut(value.accelerations_3d, first, count);
  out.angular_velocities_3d = cut(value.angular_velocities_3d, first, count);
  out.position_covariances_3d =
      cut(value.position_covariances_3d, first, count);
  return out;
}
template <typename Group>
void check_columns(const Group &value, std::size_t count) {
  check_column(value.positions, count, {3});
  check_column(value.headings, count);
  check_column(value.velocities, count, {2});
  check_column(value.accelerations, count, {2});
  check_column(value.labels, count);
  check_column(value.orientations, count, {4});
  if constexpr (std::is_same_v<Group, PolygonObjects>) {
    check_column(value.heights, count);
    check_column(value.footprint_available, count);
  } else {
    check_column(value.dimensions, count, {3});
  }
}
template <typename Group>
Group cut_columns(const Group &value, std::size_t first, std::size_t count) {
  Group out;
  out.positions = cut(value.positions, first, count);
  out.headings = cut(value.headings, first, count);
  out.velocities = cut(value.velocities, first, count);
  out.accelerations = cut(value.accelerations, first, count);
  out.labels = cut(value.labels, first, count);
  out.orientations = cut(value.orientations, first, count);
  if (value.track_ids) {
    require(first <= value.track_ids->size() &&
                count <= value.track_ids->size() - first,
            "track ID slice out of bounds");
    out.track_ids.emplace(value.track_ids->begin() + first,
                          value.track_ids->begin() + first + count);
  }
  if constexpr (std::is_same_v<Group, PolygonObjects>) {
    out.heights = cut(value.heights, first, count);
    out.footprint_available = cut(value.footprint_available, first, count);
    if (value.offsets) {
      require(value.vertices.has_value(), "polygon offsets require vertices");
      const auto begin = value.offsets->at(first),
                 end = value.offsets->at(first + count);
      require(begin >= 0 && end >= begin, "invalid polygon offsets");
      out.vertices = value.vertices->slice_rows(begin, end - begin);
      out.offsets = rebase(*value.offsets, first, count);
    }
  } else {
    out.dimensions = cut(value.dimensions, first, count);
  }
  return out;
}
template <typename Group> std::size_t object_count(const Group &group) {
  require(group.positions && !group.positions->shape().empty(),
          "object group requires positions");
  return group.positions->shape().front();
}
template <typename T>
void check_range(const std::optional<Array<T>> &column, T lo, T hi) {
  if (column)
    for (std::size_t i = 0; i < column->size(); ++i)
      if (auto v = column->get(i))
        require(*v >= lo && *v <= hi, "value outside public field range");
}
inline bool close(double actual, double expected, double atol = 1e-6) {
  return std::abs(actual - expected) <= atol + 1e-5 * std::abs(expected);
}
template <typename Group> void check_objects(const Group &group) {
  const auto n = object_count(group);
  check_columns(group, n);
  if (group.orientations) {
    for (std::size_t i = 0; i < n; ++i) {
      double squared = 0;
      unsigned known_count = 0;
      for (unsigned j = 0; j < 4; ++j)
        if (auto v = group.orientations->get(4 * i + j)) {
          squared += *v * *v;
          ++known_count;
        }
      require(
          known_count == 0 ||
              (known_count == 4 && close(std::sqrt(squared), 1)),
          "object orientation must be a known unit quaternion or fully masked");
    }
  }
  if (group.track_ids)
    require(group.track_ids->size() == n, "track ID count mismatch");
}
using Vertex = std::array<long double, 2>;
inline long double cross(const Vertex &a, const Vertex &b, const Vertex &c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}
// With overlapping projections on both axes, opposite orientations (including
// touching or collinear edges) identify an intersection.
inline bool intersects(const Vertex &a, const Vertex &b, const Vertex &c,
                       const Vertex &d) {
  for (unsigned axis = 0; axis < 2; ++axis)
    if (std::max(a[axis], b[axis]) < std::min(c[axis], d[axis]) ||
        std::max(c[axis], d[axis]) < std::min(a[axis], b[axis]))
      return false;
  auto sign = [](long double n) { return (n > 0) - (n < 0); };
  return sign(cross(a, b, c)) * sign(cross(a, b, d)) <= 0 &&
         sign(cross(c, d, a)) * sign(cross(c, d, b)) <= 0;
}
inline void check_ring(const Array<double> &vertices, std::size_t first,
                       std::size_t last) {
  const auto n = last - first;
  require(n >= 3, "polygon needs at least three vertices");
  auto point = [&](std::size_t i) {
    const auto k = 2 * (first + i % n);
    return Vertex{vertices.at(k), vertices.at(k + 1)};
  };
  long double area = 0;
  const auto origin = point(0);
  for (std::size_t i = 0; i < n; ++i) {
    auto a = point(i), b = point(i + 1), c = point(i + 2);
    require(std::isfinite(a[0]) && std::isfinite(a[1]) && a != b,
            "invalid polygon vertex");
    if (cross(a, b, c) == 0)
      require((b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) > 0,
              "polygon edges overlap");
    area += cross(origin, a, b);
    for (std::size_t j = i + 2; j < n; ++j) {
      if (i == 0 && j + 1 == n)
        continue;
      require(!intersects(a, b, point(j), point(j + 1)),
              "polygon edges intersect");
    }
  }
  require(area > 0, "polygon must be counterclockwise with positive area");
}
inline void check_polygon(const PolygonObjects &group) {
  if (!group.vertices && !group.offsets && !group.footprint_available)
    return;
  require(group.vertices && group.offsets && group.footprint_available,
          "polygon vertices/offsets/availability must be present together");
  require(group.vertices->shape().size() == 2 &&
              group.vertices->shape()[1] == 2,
          "polygon vertices require shape [V,2]");
  known(*group.vertices);
  const auto n = object_count(group);
  offsets(*group.offsets, n, group.vertices->shape()[0]);
  known(*group.footprint_available);
  missing_ranges(*group.footprint_available, *group.offsets);
  for (std::size_t i = 0; i < n; ++i)
    if (group.footprint_available->at(i))
      check_ring(*group.vertices, group.offsets->at(i),
                 group.offsets->at(i + 1));
}
inline void check_labels(const Objects &value,
                         const std::optional<LabelTaxonomy> &taxonomy) {
  bool builtin = !taxonomy || taxonomy->version == default_label_taxonomy;
  if (!builtin && taxonomy->mapping.empty())
    return;
  auto check = [&](const auto &group) {
    if (group && group->labels)
      for (std::size_t i = 0; i < group->labels->size(); ++i)
        if (auto id = group->labels->get(i))
          require(builtin ? perception_label_name_v1(*id) != nullptr
                          : taxonomy->mapping.count(*id) != 0,
                  "unknown public category index");
  };
  check(value.boxes);
  check(value.cylinders);
  check(value.polygons);
}
inline void check_annotations(const Objects &value) {
  if (value.boxes)
    check_objects(*value.boxes);
  if (value.cylinders)
    check_objects(*value.cylinders);
  if (value.polygons) {
    check_objects(*value.polygons);
    check_polygon(*value.polygons);
  }
}
template <typename Group>
void check_group(const std::optional<Group> &group,
                 const std::optional<Array<int64_t>> &boundaries,
                 const Array<bool> &available) {
  require(bool(group) == bool(boundaries),
          "object group and time offsets must occur together");
  if (!group)
    return;
  offsets(*boundaries, available.size(), object_count(*group));
  missing_ranges(available, *boundaries);
}
inline void check_signals(const TrafficLights &value) {
  if (!value.group_ids) {
    require(!value.element_offsets && !value.element_colors &&
                !value.element_shapes && !value.element_statuses &&
                !value.element_confidences && !value.element_timestamps_ns,
            "signal elements require group IDs");
    return;
  }
  shape(*value.group_ids, {value.group_ids->size()});
  known(*value.group_ids);
  require(value.element_offsets && value.element_colors,
          "signal groups require element offsets and colors");
  const auto e = value.element_colors->size();
  offsets(*value.element_offsets, value.group_ids->size(), e);
  check_column(value.element_colors, e);
  check_column(value.element_shapes, e);
  check_column(value.element_statuses, e);
  check_column(value.element_confidences, e);
  check_column(value.element_timestamps_ns, e);
  check_range<int64_t>(value.element_colors, 0, 4);
  check_range<int64_t>(value.element_shapes, 0, 10);
  check_range<int64_t>(value.element_statuses, 0, 3);
  check_range(value.element_confidences, 0., 1.);
}
inline TrafficLights cut_signals(const TrafficLights &value, std::size_t first,
                                 std::size_t count) {
  if (!value.group_ids)
    return value;
  TrafficLights out;
  out.timestamp_ns = value.timestamp_ns;
  require(value.element_offsets.has_value(), "missing element offsets");
  const auto begin = value.element_offsets->at(first);
  const auto end = value.element_offsets->at(first + count);
  require(begin >= 0 && end >= begin, "invalid element range");
  out.group_ids = value.group_ids->slice_rows(first, count);
  out.element_offsets = rebase(*value.element_offsets, first, count);
  out.element_colors = cut(value.element_colors, begin, end - begin);
  out.element_shapes = cut(value.element_shapes, begin, end - begin);
  out.element_statuses = cut(value.element_statuses, begin, end - begin);
  out.element_confidences = cut(value.element_confidences, begin, end - begin);
  out.element_timestamps_ns =
      cut(value.element_timestamps_ns, begin, end - begin);
  return out;
}
template <typename Group>
std::optional<Group> cut_group(const std::optional<Group> &group,
                               const std::optional<Array<int64_t>> &boundaries,
                               std::size_t first, std::size_t count) {
  if (!group)
    return std::nullopt;
  require(boundaries.has_value(), "missing object offsets");
  const auto begin = boundaries->at(first);
  const auto end = boundaries->at(first + count);
  require(begin >= 0 && end >= begin, "invalid object range");
  return cut_columns(*group, begin, end - begin);
}
inline Objects cut_annotations(const ObjectSequence &sequence,
                               std::size_t first, std::size_t count) {
  return {cut_group(sequence.values.boxes, sequence.box_offsets, first, count),
          cut_group(sequence.values.cylinders, sequence.cylinder_offsets, first,
                    count),
          cut_group(sequence.values.polygons, sequence.polygon_offsets, first,
                    count),
          std::nullopt};
}
// Why a row-major [3,3] position covariance is unusable, or nullptr. The one
// rule of both SDKs and the ROS2 generator. With tau = 1e-9 * (1 + |trace C|),
// C is symmetric when the differences of its three pairs of mirrored entries
// have a Euclidean norm of at most tau, and positive semidefinite when its
// symmetric part plus tau*I has a Cholesky factor: every eigenvalue is then
// above -tau. The tolerance is independent of the Scene axes.
inline const char *covariance_fault(const double *c) {
  for (unsigned i = 0; i < 9; ++i)
    if (!std::isfinite(c[i]))
      return "position covariance must be finite";
  const double tau = 1e-9 * (1 + std::abs(c[0] + c[4] + c[8]));
  const double a = c[1] - c[3], b = c[2] - c[6], e = c[5] - c[7];
  if (std::sqrt(a * a + b * b + e * e) > tau)
    return "position covariance must be symmetric";
  const double xy = 0.5 * c[1] + 0.5 * c[3], xz = 0.5 * c[2] + 0.5 * c[6],
               yz = 0.5 * c[5] + 0.5 * c[7];
  const double d0 = c[0] + tau, l10 = xy / d0, l20 = xz / d0;
  const double d1 = c[4] + tau - l10 * xy, l21 = (yz - l20 * xy) / d1;
  const double d2 = c[8] + tau - l20 * xz - l21 * l21 * d1;
  if (!(d0 > 0 && d1 > 0 && d2 > 0))
    return "position covariance must be positive semidefinite";
  return nullptr;
}
// A [3,3] covariance row: fully known or fully masked, and usable.
inline void check_covariance(const double *c, const Array<double> &column,
                             std::size_t offset) {
  unsigned known = 0;
  for (unsigned i = 0; i < 9; ++i)
    known += !column.masked(offset + i);
  require(known == 0 || known == 9,
          "position covariance must be fully known or fully masked");
  if (!known)
    return;
  const char *fault = covariance_fault(c);
  require(!fault, fault ? fault : "");
}
inline void check_pose(const double *m, const Array<double> *column = nullptr,
                       std::size_t offset = 0, bool ego = false) {
  unsigned known = 0, rotation_known = 0;
  for (unsigned i = 0; i < 16; ++i) {
    if (column && column->masked(offset + i))
      continue;
    ++known;
    require(std::isfinite(m[i]), "pose must be finite");
    if (i < 12 && i % 4 != 3)
      ++rotation_known;
    if (i >= 12) {
      const double expected = i == 15 ? 1. : 0.;
      require(ego ? m[i] == expected : close(m[i], expected, 1e-8),
              "invalid homogeneous row");
    }
  }
  require(ego || known == 0 || known == 16, "partial rigid transform");
  if (!rotation_known)
    return;
  require(rotation_known == 9, "partial rotation");
  for (unsigned i = 0; i < 3; ++i)
    for (unsigned j = i; j < 3; ++j)
      require(close(m[i] * m[j] + m[4 + i] * m[4 + j] + m[8 + i] * m[8 + j],
                    i == j ? 1. : 0.),
              "rotation must be orthonormal");
  const double det = m[0] * (m[5] * m[10] - m[6] * m[9]) -
                     m[1] * (m[4] * m[10] - m[6] * m[8]) +
                     m[2] * (m[4] * m[9] - m[5] * m[8]);
  require(close(det, 1), "rotation must be right-handed");
}
inline void check_registration(const std::optional<Pose2D> &planar,
                               const std::optional<Transform3D> &spatial) {
  if (planar) {
    const auto &p = *planar;
    require(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]),
            "invalid planar origin");
  }
  if (spatial)
    check_pose(spatial->data());
}
// Unicode White_Space plus the four ASCII separators used by Python
// str.strip().
inline bool tag_boundary_space(std::string_view part) {
  constexpr std::string_view ascii = " \t\r\n\v\f\x1c\x1d\x1e\x1f";
  if (ascii.find(part.front()) != ascii.npos ||
      ascii.find(part.back()) != ascii.npos)
    return true;
  for (std::string_view space :
       {"\xc2\x85", "\u00a0", "\u1680", "\u2000", "\u2001", "\u2002", "\u2003",
        "\u2004", "\u2005", "\u2006", "\u2007", "\u2008", "\u2009", "\u200a",
        "\u2028", "\u2029", "\u202f", "\u205f", "\u3000"}) {
    if (part.size() >= space.size() &&
        (part.substr(0, space.size()) == space ||
         part.substr(part.size() - space.size()) == space))
      return true;
  }
  return false;
}
inline std::vector<std::string>
normalized_tags(const std::vector<std::string> &tags) {
  std::vector<std::string> result;
  for (const auto &tag : tags) {
    const auto sep = tag.find(':');
    require(sep != std::string::npos && sep && sep + 1 < tag.size(),
            "expected key:value tag");
    std::string_view view(tag);
    require(!tag_boundary_space(view.substr(0, sep)) &&
                !tag_boundary_space(view.substr(sep + 1)),
            "unexpected whitespace at tag boundary");
    if (std::find(result.begin(), result.end(), tag) == result.end())
      result.push_back(tag);
  }
  return result;
}
inline void check_ids(const Objects &objects,
                      std::vector<std::string_view> &ids,
                      const ObjectSequence *sequence = nullptr,
                      std::size_t row = 0) {
  ids.clear();
  auto collect = [&](const auto &group, auto member) {
    if (!group || !group->track_ids)
      return;
    std::size_t first = 0;
    std::size_t last = group->track_ids->size();
    if (sequence) {
      const auto &bounds = (sequence->*member).value();
      first = bounds.at(row);
      last = bounds.at(row + 1);
    }
    for (auto i = first; i < last; ++i)
      if (const auto &id = group->track_ids->at(i))
        ids.emplace_back(*id);
  };
  collect(objects.boxes, &ObjectSequence::box_offsets);
  collect(objects.cylinders, &ObjectSequence::cylinder_offsets);
  collect(objects.polygons, &ObjectSequence::polygon_offsets);
  std::sort(ids.begin(), ids.end());
  require(std::adjacent_find(ids.begin(), ids.end()) == ids.end(),
          "duplicate track ID in one batch");
}
} // namespace scene_detail

// Validate the shared physical data contract independently of consumer
// profiles.
inline void validate_tags(const TagSet &tags) {
  using namespace scene_detail;
  std::set<std::tuple<std::string, std::string, decltype(Tag::timing)>> seen;
  for (const auto &tag : tags) {
    require(!tag.key.empty() && tag.key.find(':') == std::string::npos &&
                !tag_boundary_space(tag.key),
            "invalid tag key");
    require(!tag.value.empty() && !tag_boundary_space(tag.value),
            "invalid tag value");
    if (const auto *span = std::get_if<TagInterval>(&tag.timing)) {
      require(span->start_ns < span->end_ns, "invalid tag interval");
      require(!span->key_ns || (span->start_ns <= *span->key_ns &&
                                *span->key_ns < span->end_ns),
              "tag interval key_ns must fall within the interval");
    }
    require(seen.emplace(tag.key, tag.value, tag.timing).second,
            "duplicate tag");
  }
}
inline std::vector<std::string> scene_tags(const TagSet &tags,
                                           const T4Scene &scene,
                                           TagScope scope = TagScope::Window) {
  const auto first = scene.timestamps_ns.at(
      scope == TagScope::Anchor ? scene.current_index : 0);
  const auto last = scene.timestamps_ns.at(
      scope == TagScope::Anchor ? scene.current_index : scene.size() - 1);
  std::vector<std::string> result;
  for (const auto &tag : tags) {
    if (const auto *at = std::get_if<int64_t>(&tag.timing)) {
      if (*at < first || *at > last)
        continue;
    } else if (const auto *span = std::get_if<TagInterval>(&tag.timing)) {
      if (span->start_ns > last || span->end_ns <= first)
        continue;
    }
    result.push_back(tag.key + ":" + tag.value);
  }
  return scene_detail::normalized_tags(result);
}
inline void PerceptionOutput::validate() const {
  using namespace scene_detail;
  check_annotations(objects);
  std::vector<std::string_view> ids;
  check_ids(objects, ids);
  const auto n = (objects.boxes ? object_count(*objects.boxes) : 0) +
                 (objects.cylinders ? object_count(*objects.cylinders) : 0) +
                 (objects.polygons ? object_count(*objects.polygons) : 0);
  for (const auto *column : {&label_probabilities, &existence_probabilities}) {
    check_column(*column, n);
    check_range<double>(*column, 0.0, 1.0);
  }
}
inline SceneOutput SceneOutput::for_scene(const T4Scene &scene) {
  return {scene.scene_metadata.scene_id,
          scene.timestamps_ns.at(scene.current_index)};
}
inline bool SceneOutput::is_for(const T4Scene &scene) const {
  return scene_id == scene.scene_metadata.scene_id &&
         scene.current_index < scene.size() &&
         timestamp_ns == scene.timestamps_ns.at(scene.current_index);
}
inline const SceneOutput *SceneOutputs::find(const T4Scene &scene) const {
  return find(scene, scene.current_index);
}
inline const SceneOutput *SceneOutputs::find(const T4Scene &scene,
                                             size_t index) const {
  if (index >= scene.size())
    return nullptr;
  const auto matches = [&](const SceneOutput &row) {
    return row.scene_id == scene.scene_metadata.scene_id &&
           row.timestamp_ns == scene.timestamps_ns.at(index);
  };
  if (index < outputs.size() && matches(outputs[index]))
    return &outputs[index];
  for (const auto &output : outputs)
    if (matches(output))
      return &output;
  return nullptr;
}
inline void SceneOutputs::validate() const {
  std::set<std::pair<std::string, int64_t>> keys;
  for (const auto &output : outputs) {
    output.validate();
    scene_detail::require(
        keys.emplace(output.scene_id, output.timestamp_ns).second,
        "one output per Scene anchor is allowed");
  }
}
inline void SceneOutput::validate() const {
  scene_detail::require(!scene_id.empty(),
                        "output scene_id must be a nonempty string");
  if (planning_output)
    planning_output->validate(timestamp_ns);
  if (perception_output)
    perception_output->validate();
}
inline void T4Scene::validate() const {
  using namespace scene_detail;
  const auto count = size();
  shape(timestamps_ns, {count});
  known(timestamps_ns);
  require(count > 0 && current_index < count,
          "Scene requires a nonempty grid and valid current index");
  uint64_t step = 0;
  for (std::size_t i = 1; i < count; ++i) {
    const auto previous = timestamps_ns.at(i - 1), next = timestamps_ns.at(i);
    require(next > previous, "Scene times must increase strictly");
    const auto delta = uint64_t(next) - uint64_t(previous);
    require(delta <= uint64_t(std::numeric_limits<int64_t>::max()),
            "Scene interval exceeds int64");
    if (i == 1)
      step = delta;
    require(step == delta, "Scene grid must be equally spaced");
  }
  check_column(frame_indices, count);
  if (frame_indices)
    known(*frame_indices);
  check_column(goal_poses_3d, count, {4, 4});
  check_column(start_poses_3d, count, {4, 4});
  validate_tags(scene_metadata.tags);
  require(scene_metadata.object_annotation_source >=
                  ObjectAnnotationSource::Unspecified &&
              scene_metadata.object_annotation_source <=
                  ObjectAnnotationSource::AutoLabel,
          "unknown object annotation source");
  auto valid_name = [](const std::string &value) {
    return !value.empty() && !tag_boundary_space(value);
  };
  if (scene_metadata.tag_taxonomy) {
    const auto &taxonomy = *scene_metadata.tag_taxonomy;
    require(valid_name(taxonomy.version), "invalid tag taxonomy version");
    require(!taxonomy.description || valid_name(*taxonomy.description),
            "invalid tag taxonomy description");
  }
  if (scene_metadata.label_taxonomy) {
    const auto &taxonomy = *scene_metadata.label_taxonomy;
    require(valid_name(taxonomy.version), "invalid label taxonomy version");
    if (!taxonomy.mapping.empty()) {
      bool builtin = taxonomy.version == default_label_taxonomy;
      if (builtin)
        require(taxonomy.mapping.size() == perception_label_count_v1,
                "incomplete built-in vocabulary");
      for (const auto &[id, name] : taxonomy.mapping) {
        require(valid_name(name), "invalid class name");
        if (builtin)
          require(perception_label_name_v1(id) &&
                      name == perception_label_name_v1(id),
                  "inline mapping conflicts with built-in vocabulary");
      }
    }
  }
  if (object_annotations)
    check_labels(object_annotations->values, scene_metadata.label_taxonomy);
  if (outputs) {
    outputs->validate();
    for (const auto &row : outputs->outputs) {
      require(row.scene_id == scene_metadata.scene_id &&
                  std::binary_search(timestamps_ns.data(),
                                     timestamps_ns.data() + count,
                                     row.timestamp_ns),
              "output must match the Scene ID and a frame timestamp");
      if (row.perception_output)
        check_labels(row.perception_output->objects,
                     scene_metadata.label_taxonomy);
    }
  }
  if (global_origin_3d)
    check_pose(global_origin_3d->data());
  if (goal_poses_3d)
    for (std::size_t i = 0; i < count; ++i)
      check_pose(goal_poses_3d->data() + 16 * i, &*goal_poses_3d, 16 * i);
  if (start_poses_3d)
    for (std::size_t i = 0; i < count; ++i)
      check_pose(start_poses_3d->data() + 16 * i, &*start_poses_3d, 16 * i);
  if (ego) {
    check_columns(*ego, count);
    if (ego->available)
      known(*ego->available);
    for (std::size_t i = 0; i < count; ++i) {
      if (ego->available && !ego->available->at(i))
        continue;
      if (ego->poses_3d)
        check_pose(ego->poses_3d->data() + 16 * i, &*ego->poses_3d, 16 * i,
                   true);
      if (ego->position_covariances_3d)
        check_covariance(ego->position_covariances_3d->data() + 9 * i,
                         *ego->position_covariances_3d, 9 * i);
      auto indicator = scalar(ego->turn_indicators, i);
      require(!indicator || (*indicator >= 0 && *indicator <= 4),
              "invalid turn indicator");
    }
  }
  std::vector<std::string_view> ids;
  if (object_annotations) {
    const auto &s = *object_annotations;
    shape(s.available, {count});
    known(s.available);
    check_column(s.timestamps_ns, count);
    require(!s.values.timestamp_ns,
            "packed annotations cannot have a batch timestamp");
    check_annotations(s.values);
    check_group(s.values.boxes, s.box_offsets, s.available);
    check_group(s.values.cylinders, s.cylinder_offsets, s.available);
    check_group(s.values.polygons, s.polygon_offsets, s.available);
    for (std::size_t i = 0; i < count; ++i)
      check_ids(s.values, ids, &s, i);
  }
  if (traffic_lights) {
    const auto &s = *traffic_lights;
    shape(s.available, {count});
    known(s.available);
    check_column(s.timestamps_ns, count);
    require(!s.values.timestamp_ns,
            "packed signals cannot have a batch timestamp");
    check_signals(s.values);
    offsets(s.group_offsets, count,
            s.values.group_ids ? s.values.group_ids->size() : 0);
    missing_ranges(s.available, s.group_offsets);
    if (!s.values.group_ids)
      for (std::size_t i = 0; i < count; ++i)
        require(!s.available.at(i), "available signals require group columns");
  }
  if (routes) {
    shape(routes->indices, {count});
    known(routes->indices);
    for (std::size_t i = 0; i < count; ++i) {
      const auto index = routes->indices.at(i);
      require(index == -1 ||
                  (index >= 0 && uint64_t(index) < routes->rows.size()),
              "route index out of range");
    }
    for (const auto &route : routes->rows)
      for (const auto &segment : route.segments) {
        require(!segment.lane_ids.empty(),
                "route segment must contain lane IDs");
        if (segment.preferred_lane_id)
          require(std::find(segment.lane_ids.begin(), segment.lane_ids.end(),
                            *segment.preferred_lane_id) !=
                      segment.lane_ids.end(),
                  "preferred lane must belong to its segment");
      }
  }
  if (map) {
    require((map->lanelet_map && map->sha256.empty()) ||
                (map->sha256.size() == 64 &&
                 std::all_of(map->sha256.begin(), map->sha256.end(),
                             [](char c) {
                               return (c >= '0' && c <= '9') ||
                                      (c >= 'a' && c <= 'f');
                             })),
            "invalid map SHA256");
    require(map->scope == MapScope::Full || map->scope == MapScope::Local,
            "explicit map scope required");
    require(map->has_elevation.has_value(),
            "explicit map elevation flag required");
    check_registration(map->global_origin, map->global_origin_3d);
  }
  if (cameras) {
    require(cameras->size() == count, "camera sequence length mismatch");
    for (const auto &row : *cameras)
      if (row) {
        std::set<std::string> names;
        for (const auto &camera : row->cameras) {
          require(names.insert(camera.name).second, "duplicate camera name");
          if (camera.image)
            require(camera.image->shape().size() == 3 &&
                        camera.image->shape()[2] == 3,
                    "camera image requires shape [H,W,3]");
          if (camera.distortion)
            shape(*camera.distortion, {camera.distortion->size()});
          if (camera.annotations) {
            check_annotations(*camera.annotations);
            check_labels(*camera.annotations, scene_metadata.label_taxonomy);
            check_ids(*camera.annotations, ids);
          }
        }
      }
  }
  if (lidar) {
    require(lidar->size() == count, "lidar sequence length mismatch");
    for (const auto &row : *lidar)
      if (row && row->lidar_pc)
        require(row->lidar_pc->shape().size() == 2 &&
                    row->lidar_pc->shape()[1] == 5,
                "point cloud requires shape [N,5]");
  }
}

inline T4Scene T4Scene::slice_time(std::size_t start, std::size_t stop) const {
  return slice_time(start, stop, {});
}

inline T4Scene
T4Scene::slice_time(std::size_t start, std::size_t stop,
                    const SliceModelData &slice_model_data) const {
  using namespace scene_detail;
  require(start < stop && stop <= size() && current_index >= start &&
              current_index < stop,
          "time window must be in bounds and retain the current row");
  const auto count = stop - start;
  T4Scene out;
  out.scene_metadata = scene_metadata;
  out.global_origin_3d = global_origin_3d;
  out.map = map;
  if (model_data && !model_data->empty()) {
    require(bool(slice_model_data),
            "nonempty model_data requires a slice_model_data callback");
    out.model_data = slice_model_data(*model_data, start, stop);
  } else
    out.model_data = model_data;
  if (outputs) {
    auto &rows = out.outputs.emplace().outputs;
    for (const auto &row : outputs->outputs)
      if (timestamps_ns.at(start) <= row.timestamp_ns &&
          row.timestamp_ns <= timestamps_ns.at(stop - 1))
        rows.push_back(row);
  }
  out.timestamps_ns = timestamps_ns.slice_rows(start, count);
  out.current_index = current_index - start;
  out.frame_indices = cut(frame_indices, start, count);
  out.goal_poses_3d = cut(goal_poses_3d, start, count);
  out.start_poses_3d = cut(start_poses_3d, start, count);
  if (ego)
    out.ego = cut_columns(*ego, start, count);
  if (object_annotations) {
    auto &s = out.object_annotations.emplace();
    s.values = cut_annotations(*object_annotations, start, count);
    s.available = object_annotations->available.slice_rows(start, count);
    s.timestamps_ns = cut(object_annotations->timestamps_ns, start, count);
    if (object_annotations->box_offsets)
      s.box_offsets = rebase(*object_annotations->box_offsets, start, count);
    if (object_annotations->cylinder_offsets)
      s.cylinder_offsets =
          rebase(*object_annotations->cylinder_offsets, start, count);
    if (object_annotations->polygon_offsets)
      s.polygon_offsets =
          rebase(*object_annotations->polygon_offsets, start, count);
  }
  if (traffic_lights) {
    auto &s = out.traffic_lights.emplace();
    const auto first = traffic_lights->group_offsets.at(start);
    const auto last = traffic_lights->group_offsets.at(start + count);
    require(first >= 0 && last >= first, "invalid signal range");
    s.values = cut_signals(traffic_lights->values, first, last - first);
    s.group_offsets = rebase(traffic_lights->group_offsets, start, count);
    s.available = traffic_lights->available.slice_rows(start, count);
    s.timestamps_ns = cut(traffic_lights->timestamps_ns, start, count);
  }
  if (routes) {
    std::map<int64_t, int64_t> used;
    auto indices = routes->indices.slice_rows(start, count).clone();
    for (std::size_t i = 0; i < count; ++i) {
      const auto selected = indices.at(i);
      require(selected >= -1, "invalid route index");
      if (selected >= 0)
        used.emplace(selected, 0);
    }
    if (!used.empty()) {
      auto &compact = out.routes.emplace();
      for (auto &[original, local] : used) {
        local = compact.rows.size();
        compact.rows.push_back(routes->rows.at(original));
      }
      for (std::size_t i = 0; i < count; ++i)
        if (indices.at(i) >= 0)
          indices.set(i, used.at(indices.at(i)));
      compact.indices = std::move(indices);
    }
  }
  if (cameras) {
    require(stop <= cameras->size(), "camera sequence too short");
    out.cameras = std::vector<std::optional<Cameras>>(
        cameras->begin() + start, cameras->begin() + start + count);
  }
  if (lidar) {
    require(stop <= lidar->size(), "lidar sequence too short");
    out.lidar = std::vector<std::optional<Lidar>>(lidar->begin() + start,
                                                  lidar->begin() + stop);
  }
  return out;
}

inline T4Frame T4Scene::frame_at(std::size_t index) const {
  using namespace scene_detail;
  if (index >= size())
    throw std::out_of_range("frame index out of range");
  T4Frame out;
  out.timestamp_ns = timestamps_ns.at(index);
  out.frame_index =
      frame_indices ? frame_indices->at(index) : static_cast<int64_t>(index);
  if (index == current_index)
    out.model_data = model_data;
  out.map = map;
  out.global_origin_3d = global_origin_3d;
  out.goal_pose_3d = row(goal_poses_3d, index);
  out.start_pose_3d = row(start_poses_3d, index);
  if (ego && (!ego->available || ego->available->at(index))) {
    out.ego_status.emplace();
    auto &e = *out.ego_status;
    e.ego_shape = ego->shape;
    e.ego_pose_3d = row(ego->poses_3d, index);
    e.ego_velocity_3d = row(ego->velocities_3d, index);
    e.ego_acceleration_3d = row(ego->accelerations_3d, index);
    e.angular_velocity_3d = row(ego->angular_velocities_3d, index);
    e.position_covariance_3d = row(ego->position_covariances_3d, index);
    e.tire_steering_angle = scalar(ego->tire_steering_angles, index);
    e.steering_wheel_angle = scalar(ego->steering_wheel_angles, index);
    e.turn_indicator = scalar(ego->turn_indicators, index);
    e.odometry_timestamp_ns = scalar(ego->odometry_timestamps_ns, index);
    e.acceleration_timestamp_ns =
        scalar(ego->acceleration_timestamps_ns, index);
    e.tire_steering_timestamp_ns =
        scalar(ego->tire_steering_timestamps_ns, index);
    e.steering_wheel_timestamp_ns =
        scalar(ego->steering_wheel_timestamps_ns, index);
    e.turn_indicator_timestamp_ns =
        scalar(ego->turn_indicator_timestamps_ns, index);
  }
  if (object_annotations && object_annotations->available.at(index)) {
    out.annotations = cut_annotations(*object_annotations, index, 1);
    out.annotations->timestamp_ns =
        scalar(object_annotations->timestamps_ns, index);
  }
  if (traffic_lights && traffic_lights->available.at(index)) {
    const auto begin = traffic_lights->group_offsets.at(index);
    const auto end = traffic_lights->group_offsets.at(index + 1);
    require(begin >= 0 && end >= begin, "invalid signal range");
    out.traffic_lights =
        cut_signals(traffic_lights->values, begin, end - begin);
    out.traffic_lights->timestamp_ns =
        scalar(traffic_lights->timestamps_ns, index);
  }
  if (routes) {
    const auto selected = routes->indices.at(index);
    require(selected >= -1, "invalid route index");
    if (selected >= 0)
      out.route = routes->rows.at(selected);
  }
  if (cameras)
    out.cameras = cameras->at(index);
  if (const auto *output = outputs ? outputs->find(*this, index) : nullptr) {
    out.perception_output = output->perception_output;
    out.planning_output = output->planning_output;
    out.output_attributes = output->attributes;
  }
  if (lidar)
    out.lidar = lidar->at(index);
  return out;
}
inline T4Frame T4Scene::current_frame() const {
  return frame_at(current_index);
}

} // namespace t4scene
