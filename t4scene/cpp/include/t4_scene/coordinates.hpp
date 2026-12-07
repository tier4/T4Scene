#pragma once

#include <cmath>
#include <initializer_list>
#include <t4_scene/scene_ops.hpp>
#include <utility>

namespace t4scene {
namespace coordinate_detail {
inline Transform3D planar_matrix(const Pose2D &p) {
  const double c = std::cos(p[2]), s = std::sin(p[2]);
  return {c, -s, 0, p[0], s, c, 0, p[1], 0, 0, 1, 0, 0, 0, 0, 1};
}

inline Transform3D compose_rigid(const Transform3D &a, const Transform3D &b) {
  Transform3D result{};
  result[15] = 1;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      for (std::size_t j = 0; j < 3; ++j)
        result[4 * i + j] += a[4 * i + k] * b[4 * k + j];
      result[4 * i + 3] += a[4 * i + k] * b[4 * k + 3];
    }
    result[4 * i + 3] += a[4 * i + 3];
  }
  return result;
}

inline Transform3D inverse_rigid(const Transform3D &m) {
  Transform3D inverse{};
  inverse[15] = 1;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      inverse[4 * i + j] = m[4 * j + i];
      inverse[4 * i + 3] -= m[4 * j + i] * m[4 * j + 3];
    }
  }
  return inverse;
}

template <class Record> Transform3D map_transform(const Record &record) {
  if (!record.map)
    throw std::invalid_argument("map_to_scene requires a map registration");
  const auto &map = *record.map;
  if (!record.global_origin_3d || (!map.global_origin_3d && !map.global_origin))
    throw std::invalid_argument(
        "map_to_scene requires known map and Scene registrations");
  const auto map_to_world = map.global_origin_3d
                                ? *map.global_origin_3d
                                : planar_matrix(*map.global_origin);
  const auto &scene_to_world = *record.global_origin_3d;
  const Vector3 offset{map_to_world[3] - scene_to_world[3],
                       map_to_world[7] - scene_to_world[7],
                       map_to_world[11] - scene_to_world[11]};
  // Rotate the world-space difference and use the rigid homogeneous row.
  Transform3D result{};
  result[15] = 1;
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t k = 0; k < 3; ++k) {
      const double axis = scene_to_world[4 * k + i];
      for (std::size_t j = 0; j < 3; ++j)
        result[4 * i + j] += axis * map_to_world[4 * k + j];
      result[4 * i + 3] += axis * offset[k];
    }
  }
  return result;
}

// Rotate one pair of coordinates or components. Unknown inputs affect only
// outputs with a nonzero coefficient. Keep masks of all other components.
struct Rotation {
  double c, s;
  void apply(const Array<double> &input, Array<double> &out,
             std::vector<uint8_t> &mask, std::size_t i, std::size_t j,
             double origin_x = 0, double origin_y = 0) const {
    // Center points before rotation so small offsets survive large origins.
    const double x = input.get(i).value_or(origin_x) - origin_x;
    const double y = input.get(j).value_or(origin_y) - origin_y;
    out.set(i, c * x + s * y);
    out.set(j, -s * x + c * y);
    if (!mask.empty()) {
      mask[i] = (std::abs(c) > 1e-12 && input.masked(i)) ||
                (std::abs(s) > 1e-12 && input.masked(j));
      mask[j] = (std::abs(s) > 1e-12 && input.masked(i)) ||
                (std::abs(c) > 1e-12 && input.masked(j));
    }
  }
};

enum class Geometry { point, vector, pose, quaternion, heading };

struct PlanarChange {
  double yaw;
  Transform3D to_old, to_new;
  Rotation rotation, half_rotation;
  explicit PlanarChange(const Pose2D &origin)
      : yaw(origin[2]), to_old(planar_matrix(origin)),
        to_new(inverse_rigid(to_old)), rotation{to_old[0], to_old[4]},
        half_rotation{std::cos(yaw / 2), std::sin(yaw / 2)} {
    for (double v : origin)
      if (!std::isfinite(v))
        throw std::invalid_argument("origin requires finite x, y and yaw");
  }

  void rotate_pairs(
      std::optional<Array<double>> &field,
      std::initializer_list<std::pair<std::size_t, std::size_t>> pairs) const {
    if (!field || field->size() == 0)
      return;
    const auto &in = *field;
    auto out = in.clone();
    std::vector<uint8_t> mask;
    if (in.has_mask()) {
      mask.resize(in.size());
      for (std::size_t i = 0; i < in.size(); ++i)
        mask[i] = in.masked(i);
    }
    const auto stride = in.size() / in.shape().front();
    for (std::size_t i = 0; i < in.size(); i += stride)
      for (const auto &[a, b] : pairs)
        rotation.apply(in, out, mask, i + a, i + b);
    if (in.has_mask())
      out.set_mask(std::move(mask));
    field = std::move(out);
  }

  void transform(std::optional<Array<double>> &field, Geometry kind) const {
    if (!field || field->size() == 0)
      return;
    const auto &in = *field;
    auto out = in.clone();
    std::vector<uint8_t> mask;
    if (in.has_mask()) {
      mask.resize(in.size());
      for (std::size_t i = 0; i < in.size(); ++i)
        mask[i] = in.masked(i);
    }
    const auto stride = in.size() / in.shape().front();
    const double pi = std::acos(-1.);
    for (std::size_t i = 0; i < in.size(); i += stride) {
      switch (kind) {
      case Geometry::heading: {
        double angle = std::remainder(in.get(i).value_or(0) - yaw, 2 * pi);
        out.set(i, angle == pi ? -pi : angle);
        break;
      }
      case Geometry::pose:
        for (std::size_t j = 0; j < 3; ++j)
          rotation.apply(in, out, mask, i + j, i + 4 + j);
        rotation.apply(in, out, mask, i + 3, i + 7, to_old[3], to_old[7]);
        // The homogeneous row is structural. Keep any missing entries masked.
        std::fill_n(out.mutable_data() + i + 12, 3, 0.);
        out.set(i + 15, 1.);
        if (!mask.empty()) {
          bool missing_rotation = false;
          for (unsigned r = 0; r < 3; ++r)
            for (unsigned col = 0; col < 3; ++col)
              missing_rotation |= mask[i + 4 * r + col] != 0;
          if (missing_rotation)
            for (unsigned r = 0; r < 3; ++r)
              std::fill_n(mask.begin() + i + 4 * r, 3, 1);
        }
        break;
      case Geometry::quaternion:
        half_rotation.apply(in, out, mask, i, i + 1);
        Rotation{half_rotation.c, -half_rotation.s}.apply(in, out, mask, i + 2,
                                                          i + 3);
        break;
      case Geometry::point:
        rotation.apply(in, out, mask, i, i + 1, to_old[3], to_old[7]);
        break;
      case Geometry::vector:
        rotation.apply(in, out, mask, i, i + 1);
        break;
      }
    }
    if (in.has_mask())
      out.set_mask(std::move(mask));
    field = std::move(out);
  }

  // R C R^T for [T,3,3] covariances: rotate each row's x/y pair, then each
  // column's. Masks follow the same dependencies as a rotated vector.
  void covariances(std::optional<Array<double>> &field) const {
    rotate_pairs(field, {{0, 1}, {3, 4}, {6, 7}});
    rotate_pairs(field, {{0, 3}, {1, 4}, {2, 5}});
    if (!field)
      return;
    auto &out = *field;
    constexpr std::pair<std::size_t, std::size_t> mirrored[] = {{1, 3}, {2, 6}, {5, 7}};
    for (std::size_t i = 0; i < out.size(); i += 9) {
      for (const auto &[a, b] : mirrored) {
        const auto ab = out.get(i + a), ba = out.get(i + b);
        if (ab && ba) {
          const double mean = 0.5 * *ab + 0.5 * *ba;
          out.set(i + a, mean);
          out.set(i + b, mean);
        }
      }
    }
  }

  template <class Group> void objects(std::optional<Group> &group) const {
    if (!group)
      return;
    scene_detail::check_columns(*group, scene_detail::object_count(*group));
    transform(group->positions, Geometry::point);
    transform(group->headings, Geometry::heading);
    transform(group->velocities, Geometry::vector);
    transform(group->accelerations, Geometry::vector);
    transform(group->orientations, Geometry::quaternion);
    if constexpr (std::is_same_v<Group, PolygonObjects>) {
      if (group->vertices) {
        const auto &shape = group->vertices->shape();
        scene_detail::require(shape.size() == 2 && shape[1] == 2,
                              "polygon vertices require shape [V,2]");
        transform(group->vertices, Geometry::point);
      }
    }
  }
};
} // namespace coordinate_detail

inline Transform3D map_to_scene(const T4Scene &scene) {
  return coordinate_detail::map_transform(scene);
}
inline Transform3D map_to_scene(const T4Frame &frame) {
  return coordinate_detail::map_transform(frame);
}

inline T4Scene
T4Scene::reanchor(std::optional<Pose2D> origin,
                  const ReanchorModelData &reanchor_model_data) const {
  using namespace coordinate_detail;
  if (ego)
    scene_detail::check_columns(*ego, size());
  scene_detail::check_column(goal_poses_3d, size(), {4, 4});
  scene_detail::check_column(start_poses_3d, size(), {4, 4});
  if (!origin) {
    if (!ego || !ego->poses_3d ||
        (ego->available && !ego->available->at(current_index)))
      throw std::invalid_argument(
          "reanchor requires an origin or a known current ego pose");
    const auto pose = ego->poses_3d->row(current_index);
    origin = Pose2D{pose.at(3), pose.at(7), std::atan2(pose.at(4), pose.at(0))};
  }
  const PlanarChange change(*origin);
  auto out = *this;
  if (model_data && !model_data->empty()) {
    if (!reanchor_model_data)
      throw std::invalid_argument(
          "nonempty model_data requires a reanchor_model_data callback");
    out.model_data = reanchor_model_data(*model_data, change.to_new);
  }
  if (out.ego) {
    change.transform(out.ego->poses_3d, Geometry::pose);
    change.transform(out.ego->velocities_3d, Geometry::vector);
    change.transform(out.ego->accelerations_3d, Geometry::vector);
    change.transform(out.ego->angular_velocities_3d, Geometry::vector);
    change.covariances(out.ego->position_covariances_3d);
  }
  if (out.annotations && out.annotations->objects) {
    auto &groups = out.annotations->objects->values;
    change.objects(groups.boxes);
    change.objects(groups.cylinders);
    change.objects(groups.polygons);
  }
  if (out.output && out.output->perception_output)
    for (auto &row : *out.output->perception_output)
      if (row) {
        change.objects(row->objects.boxes);
        change.objects(row->objects.cylinders);
        change.objects(row->objects.polygons);
      }
  change.transform(out.goal_poses_3d, Geometry::pose);
  change.transform(out.start_poses_3d, Geometry::pose);
  if (global_origin_3d)
    out.global_origin_3d = compose_rigid(*global_origin_3d, change.to_old);
  return out;
}
} // namespace t4scene
