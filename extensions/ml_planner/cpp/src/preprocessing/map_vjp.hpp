// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__MAP_VJP_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__MAP_VJP_HPP_

#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/scene_input_vjp.hpp"

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace autoware::ml_planner::preprocess
{

/// Derivatives of the selected map outputs with respect to the first two rows of map_to_ego.
/// The map itself is static. The selected rows, route parts and padding are fixed by the forward.
class MapVjpTape
{
public:
  enum class Output { Lanes, Intersection, StopLine, RoadBorder, RouteWaypoints };
  using TransformJacobian = Eigen::Matrix<double, 4, 8>;

  void set_extent(const Output output, const size_t extent)
  {
    extents_[static_cast<size_t>(output)] = extent;
  }

  void add_point(const Output output, const size_t offset, const Eigen::Vector3d & point)
  {
    points_[static_cast<size_t>(output)].push_back({offset, point});
  }

  void add_waypoint(const TransformJacobian & derivative)
  {
    waypoints_.push_back(derivative);
  }

  Eigen::Matrix4d backward(const TensorCotangents & gradients, const bool normalize) const
  {
    Eigen::Matrix4d result = Eigen::Matrix4d::Zero();
    constexpr std::array names{
      "lanes", "intersection_area", "stop_lines", "road_borders", "route_waypoints"};
    const auto cotangent = [&](const size_t output) -> const float * {
      const auto found = gradients.find(names[output]);
      if (found == gradients.end()) {
        return nullptr;
      }
      if (!found->second.data || found->second.size != extents_[output]) {
        throw std::invalid_argument(std::string("invalid cotangent extent for ") + names[output]);
      }
      return found->second.data;
    };
    const double scale = normalize ? 1.0 / POSITION_SCALE : 1.0;
    for (size_t output = 0; output < points_.size(); ++output) {
      if (const auto * grad = cotangent(output)) {
        for (const auto & [offset, point] : points_[output]) {
          const Eigen::RowVector4d homogeneous(point.x(), point.y(), point.z(), 1.0);
          result.row(0) += (scale * grad[offset]) * homogeneous;
          result.row(1) += (scale * grad[offset + 1]) * homogeneous;
        }
      }
    }
    if (const auto * grad = cotangent(static_cast<size_t>(Output::RouteWaypoints))) {
      for (size_t row = 0; row < waypoints_.size(); ++row) {
        const auto * feature = grad + row * POSE_DIM;
        const Eigen::RowVector4d upstream(
          scale * feature[0], scale * feature[1], feature[2], feature[3]);
        const Eigen::Matrix<double, 1, 8> product = upstream * waypoints_[row];
        result.row(0) += product.head<4>();
        result.row(1) += product.tail<4>();
      }
    }
    return result;
  }

private:
  struct ProjectedPoint
  {
    size_t offset;
    Eigen::Vector3d point;
  };
  std::array<size_t, 5> extents_{};
  std::array<std::vector<ProjectedPoint>, 4> points_;
  std::vector<TransformJacobian> waypoints_;
};

}  // namespace autoware::ml_planner::preprocess

#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__MAP_VJP_HPP_
