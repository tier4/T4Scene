// Object geometry conversion adapted from TIER IV's t4scene-autoware-lab
// autoware/adapter/src/conversion.cpp (8aad884), Apache-2.0.
#include "observations.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <t4_scene/scene_ops.hpp>
namespace t4::scene::generation {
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
      times.set(i, measurement_time(stamp(*rows[i])));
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
  // ROS UNKNOWN,CAR,TRUCK,BUS,TRAILER,MOTORCYCLE,BICYCLE,PEDESTRIAN.
  static constexpr std::array labels{0, 2, 3, 4, 8, 5, 6, 7, 9, 10, 11, 12};
  return value < labels.size() ? labels[value] : labels.front();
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

void append_footprint(const geometry_msgs::msg::Polygon &footprint,
                      const Eigen::Matrix3d &rotation,
                      const geometry_msgs::msg::Point &position,
                      std::vector<double> &vertices) {
  if (footprint.points.size() < 3)
    return;

  const auto &first = footprint.points.front();
  const Eigen::Vector3d origin_local(first.x, first.y, first.z);
  const Eigen::Vector2d translation(position.x, position.y);
  Eigen::Vector3d previous_offset = Eigen::Vector3d::Zero();
  bool spans_area = false;
  std::vector<Eigen::Vector2d> ring;
  for (const auto &vertex : footprint.points) {
    if (!finite_xyz(vertex))
      return;
    const Eigen::Vector3d local(vertex.x, vertex.y, vertex.z);
    if (!spans_area) {
      // The Scene XY area of a triangle is proportional to its local normal
      // dotted with the Scene Z axis. Translation can round a line into a sliver.
      const Eigen::Vector3d offset = local - origin_local;
      spans_area = rotation.row(2).dot(previous_offset.cross(offset)) != 0;
      previous_offset = offset;
    }
    const Eigen::Vector2d xy = rotation.topRows<2>() * local + translation;
    if (ring.empty() || ring.back() != xy)
      ring.push_back(xy);
  }
  if (!spans_area)
    return;
  if (ring.size() > 1 && ring.front() == ring.back())
    ring.pop_back();
  const auto n = ring.size();
  if (n < 3)
    return;

  auto point = [&](size_t i) -> scene_detail::Vertex {
    return {ring[i].x(), ring[i].y()};
  };
  const auto origin = point(0);
  long double area = 0;
  for (size_t i = 1; i + 1 < n; ++i)
    area += scene_detail::cross(origin, point(i), point(i + 1));
  if (area < 0)
    std::reverse(ring.begin(), ring.end());

  Array<double> xy({n, 2});
  for (size_t i = 0; i < n; ++i) {
    xy.set(2 * i, ring[i].x());
    xy.set(2 * i + 1, ring[i].y());
  }
  // Apply the SDK's validation to the same Scene-axis coordinates we emit.
  try {
    scene_detail::check_ring(xy, 0, n);
  } catch (const std::invalid_argument &) {
    return;
  }
  vertices.insert(vertices.end(), xy.data(), xy.data() + xy.size());
}

template <class G>
void group(
    const std::vector<const autoware_perception_msgs::msg::TrackedObject *> &os,
    G *g, bool polygon_footprints) {
  std::vector<double> p, q, v, a, h, d, heights, vertices;
  std::vector<int64_t> labels, offsets{0};
  g->track_ids.emplace();
  std::vector<uint8_t> unknown_rotation, dimension_mask;
  std::vector<uint8_t> unknown_velocity, unknown_acceleration;
  for (const auto *o : os) {
    const auto &k = o->kinematics;
    const auto &pose = k.pose_with_covariance.pose;
    const auto reported_rotation = quaternion(pose.orientation);
    const bool has_rotation = valid_orientation(reported_rotation);
    unknown_rotation.push_back(!has_rotation);
    const auto &dim = o->shape.dimensions;
    p.insert(p.end(), {pose.position.x, pose.position.y, pose.position.z});
    const auto unit =
        has_rotation ? reported_rotation.normalized() : Eigen::Quaterniond::Identity();
    const auto rotation = unit.toRotationMatrix();
    q.insert(q.end(), {unit.x(), unit.y(), unit.z(), unit.w()});
    h.push_back(std::atan2(rotation(1, 0), rotation(0, 0)));
    auto append_motion = [&](const auto &linear, std::vector<double> &values,
                             std::vector<uint8_t> &missing) {
      if (has_rotation && finite_xyz(linear)) {
        const Eigen::Vector2d xy =
            rotation.topRows<2>() * Eigen::Vector3d(linear.x, linear.y, linear.z);
        if (xy.allFinite()) {
          values.insert(values.end(), {xy.x(), xy.y()});
          missing.push_back(false);
          return;
        }
      }
      values.insert(values.end(), {0.0, 0.0});
      missing.push_back(true);
    };
    append_motion(k.twist_with_covariance.twist.linear, v, unknown_velocity);
    append_motion(k.acceleration_with_covariance.accel.linear, a, unknown_acceleration);
    uint8_t label = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (const auto &c : o->classification)
      if (std::isfinite(c.probability) && c.probability > best) {
        best = c.probability;
        label = c.label;
      }
    labels.push_back(public_label(label));
    g->track_ids->emplace_back(uuid(o->object_id.uuid));
    if constexpr (std::is_same_v<G, BoxAnnotations>)
      d.insert(d.end(), {dim.y, dim.x, dim.z});
    if constexpr (std::is_same_v<G, CylinderAnnotations>) {
      const bool known_y = std::isfinite(dim.y);
      d.insert(d.end(), {known_y ? dim.y : 0.0, dim.x, dim.z});
      dimension_mask.insert(dimension_mask.end(), {uint8_t(!known_y), 0, 0});
    }
    if constexpr (std::is_same_v<G, PolygonAnnotations>) {
      heights.push_back(dim.z);
      if (!polygon_footprints)
        continue;
      if (has_rotation)
        append_footprint(o->shape.footprint, rotation, pose.position, vertices);
      offsets.push_back(vertices.size() / 2);
    }
  }
  const uint64_t n = os.size();
  g->positions = Array<double>::from_values(p, {n, 3});
  g->orientations = Array<double>::from_values(q, {n, 4});
  g->headings = Array<double>::from_values(h, {n});
  g->velocities = Array<double>::from_values(v, {n, 2});
  g->accelerations = Array<double>::from_values(a, {n, 2});
  g->labels = Array<int64_t>::from_values(labels, {n});
  auto mask = [](auto &field, const auto &missing, size_t width) {
    if (std::find(missing.begin(), missing.end(), 1) == missing.end())
      return;
    std::vector<uint8_t> bits;
    for (auto value : missing)
      bits.insert(bits.end(), width, value);
    field->set_mask(std::move(bits));
  };
  mask(g->headings, unknown_rotation, 1);
  mask(g->orientations, unknown_rotation, 4);
  mask(g->velocities, unknown_velocity, 2);
  mask(g->accelerations, unknown_acceleration, 2);
  if constexpr (std::is_same_v<G, BoxAnnotations>)
    g->dimensions = Array<double>::from_values(d, {n, 3});
  if constexpr (std::is_same_v<G, CylinderAnnotations>) {
    g->dimensions = Array<double>::from_values(d, {n, 3});
    if (std::find(dimension_mask.begin(), dimension_mask.end(), 1) != dimension_mask.end())
      g->dimensions->set_mask(std::move(dimension_mask));
  }
  if constexpr (std::is_same_v<G, PolygonAnnotations>) {
    g->heights = Array<double>::from_values(heights, {n});
    if (!polygon_footprints)
      return;
    g->vertices =
        Array<double>::from_values(vertices, {vertices.size() / 2, 2});
    g->offsets = Array<int64_t>::from_values(offsets, {n + 1});
    std::vector<bool> avail;
    for (size_t i = 0; i < n; ++i)
      avail.push_back(offsets[i + 1] > offsets[i]);
    g->footprint_available = Array<bool>::from_values(avail, {n});
  }
}

} // namespace
void check_observation(
    const autoware_perception_msgs::msg::TrackedObjects &msg) {
  std::set<std::array<uint8_t, 16>> ids;
  for (const auto &object : msg.objects) {
    const auto &shape = object.shape;
    const auto &k = object.kinematics;
    const auto &pose = k.pose_with_covariance.pose;
    if (shape.type > shape.POLYGON)
      throw std::invalid_argument("unknown tracked object shape");
    if (!ids.insert(object.object_id.uuid).second)
      throw std::invalid_argument("duplicate tracked object ID");
    const auto &dimensions = shape.dimensions;
    const bool finite_dimensions =
        std::isfinite(dimensions.z) &&
        (shape.type == shape.POLYGON || std::isfinite(dimensions.x)) &&
        (shape.type != shape.BOUNDING_BOX || std::isfinite(dimensions.y));
    if (!finite_xyz(pose.position) || !finite_dimensions)
      throw std::invalid_argument(
          "nonfinite tracked object position or dimensions");
  }
}

void check_observation(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg) {
  for (const auto &group : msg.traffic_light_groups)
    for (const auto &element : group.elements)
      if (element.color > element.WHITE || element.shape > element.CROSS ||
          element.status > element.FLASHING ||
          !(element.confidence >= 0 && element.confidence <= 1))
        throw std::invalid_argument("invalid traffic light element");
}

void pack(
    T4Scene &scene,
    const std::vector<const autoware_perception_msgs::msg::TrackedObjects *>
        &rows,
    bool polygon_footprints) {
  auto &batch = scene.annotations.emplace();
  batch.available = availability(rows);
  batch.timestamps_ns =
      timestamps(rows, [](const auto &m) { return m.header.stamp; });
  std::array<std::vector<const autoware_perception_msgs::msg::TrackedObject *>,
             3>
      groups;
  std::array<std::vector<int64_t>, 3> offsets{{{0}, {0}, {0}}};
  for (const auto *row : rows) {
    if (row)
      for (const auto &o : row->objects)
        groups[o.shape.type].push_back(&o);
    for (size_t k = 0; k < 3; ++k)
      offsets[k].push_back(groups[k].size());
  }
  auto emit = [&](size_t k, auto &field, auto &bounds) {
    if (groups[k].empty())
      return;
    group(groups[k], &field.emplace(), polygon_footprints);
    bounds =
        Array<int64_t>::from_values(std::move(offsets[k]), {rows.size() + 1});
  };
  emit(0, batch.values.boxes, batch.box_offsets);
  emit(1, batch.values.cylinders, batch.cylinder_offsets);
  emit(2, batch.values.polygons, batch.polygon_offsets);
}
void pack(
    T4Scene &scene,
    const std::vector<
        const autoware_perception_msgs::msg::TrafficLightGroupArray *> &rows) {
  auto &batch = scene.traffic_lights.emplace();
  batch.available = availability(rows);
  batch.timestamps_ns = timestamps(rows, [](const auto &m) { return m.stamp; });
  std::vector<int64_t> groups{0}, ids, offsets{0}, colors, shapes, statuses,
      times;
  std::vector<double> confidences;
  for (const auto *m : rows) {
    if (m)
      for (const auto &g : m->traffic_light_groups) {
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
      timestamps(rows, [](const auto &m) { return m.stamp; });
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
  return result;
}

void pack(T4Scene &scene, const std::vector<const RouteObservation *> &rows) {
  auto &routes = scene.routes.emplace();
  routes.indices = Array<int64_t>({rows.size()});
  auto &goals =
      scene.goal_poses_3d.emplace(std::vector<uint64_t>{rows.size(), 4, 4});
  std::map<const RouteObservation *, int64_t> indices;
  std::vector<uint8_t> missing;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto *observation = rows[i];
    missing.insert(missing.end(), 16, !observation);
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
}
} // namespace t4::scene::generation
