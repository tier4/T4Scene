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

#ifndef T4SCENE_ML_PLANNER__SCENE_INPUT_VJP_IMPL_HPP_
#define T4SCENE_ML_PLANNER__SCENE_INPUT_VJP_IMPL_HPP_

#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/scene_input_vjp.hpp"
#include "map_vjp.hpp"

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace autoware::ml_planner::preprocess
{
namespace scene_input_vjp
{
/// The only source pose columns used by the model's planar projection.
struct ProjectedPose
{
  Eigen::Vector3d origin;
  Eigen::Vector3d heading;
  Eigen::Vector2d projected_heading;
  float cos_yaw;
  float sin_yaw;
};

inline ProjectedPose trace_pose(
  const Eigen::Matrix4d & source, const Eigen::Matrix4d & projected,
  const std::array<float, POSE_DIM> & model_pose)
{
  return {
    source.block<3, 1>(0, 3), source.block<3, 1>(0, 0), projected.block<2, 1>(0, 0), model_pose[2],
    model_pose[3]};
}

struct MotionProjection
{
  Eigen::Vector3d d_vector{Eigen::Vector3d::Zero()};
  Eigen::Vector3d d_axis{Eigen::Vector3d::Zero()};
};

struct EgoRow
{
  std::optional<ProjectedPose> pose;
  MotionProjection velocity;
  MotionProjection yaw_rate;
  bool steering_available{false};
};

struct NeighborUse
{
  std::size_t output_row;
  std::size_t source_pose;
};

inline const float * cotangent(
  const TensorCotangents & values, const char * name, const std::size_t expected_size)
{
  const auto where = values.find(name);
  if (where == values.end()) {
    return nullptr;
  }
  if (!where->second.data || where->second.size != expected_size) {
    throw std::invalid_argument(std::string("invalid cotangent extent for ") + name);
  }
  return where->second.data;
}

/// VJP of a rigid inverse [R^T, -R^T t], keeping its homogeneous row constant.
inline Eigen::Matrix4d rigid_inverse_vjp(
  const Eigen::Matrix4d & source, const Eigen::Matrix4d & inverse_cotangent)
{
  Eigen::Matrix4d result = Eigen::Matrix4d::Zero();
  result.block<3, 3>(0, 0) =
    inverse_cotangent.block<3, 3>(0, 0).transpose() -
    source.block<3, 1>(0, 3) * inverse_cotangent.block<3, 1>(0, 3).transpose();
  result.block<3, 1>(0, 3) = -source.block<3, 3>(0, 0) * inverse_cotangent.block<3, 1>(0, 3);
  return result;
}

inline void pose_vjp(
  const ProjectedPose & pose, const Eigen::Matrix4d & transform, const float * cotangent,
  const double position_scale, Eigen::Matrix4d & transform_cotangent,
  Eigen::Vector3d * origin_cotangent = nullptr, Eigen::Vector3d * heading_cotangent = nullptr)
{
  const Eigen::Vector2d position_grad(cotangent[0] / position_scale, cotangent[1] / position_scale);
  transform_cotangent.block<2, 3>(0, 0) += position_grad * pose.origin.transpose();
  transform_cotangent.block<2, 1>(0, 3) += position_grad;
  if (origin_cotangent) {
    *origin_cotangent += transform.block<2, 3>(0, 0).transpose() * position_grad;
  }

  const double squared_norm = pose.projected_heading.squaredNorm();
  if (squared_norm == 0.0) {
    return;  // No well-defined yaw derivative when the heading projects to a point.
  }
  const double yaw_grad = -static_cast<double>(pose.sin_yaw) * cotangent[2] +
                          static_cast<double>(pose.cos_yaw) * cotangent[3];
  const Eigen::Vector2d heading_grad(-pose.projected_heading.y(), pose.projected_heading.x());
  const Eigen::Vector2d heading_vjp = (yaw_grad / squared_norm) * heading_grad;
  transform_cotangent.block<2, 3>(0, 0) += heading_vjp * pose.heading.transpose();
  if (heading_cotangent) {
    *heading_cotangent += transform.block<2, 3>(0, 0).transpose() * heading_vjp;
  }
}
}  // namespace scene_input_vjp

struct SceneInputTape::Impl
{
  static constexpr bool enabled = true;
  Eigen::Matrix4d ego_pose;
  Eigen::Matrix4d scene_to_map;
  Eigen::Matrix4d scene_to_ego;
  Eigen::Matrix4d ego_to_map;
  std::size_t current{};
  std::array<std::size_t, 4> input_sizes{};
  bool normalized{false};
  std::array<scene_input_vjp::EgoRow, INPUT_T_WITH_CURRENT> ego;
  std::optional<scene_input_vjp::ProjectedPose> goal;
  std::vector<scene_input_vjp::ProjectedPose> neighbor_poses;
  std::vector<scene_input_vjp::NeighborUse> neighbor_uses;
  MapVjpTape map;

  static auto trace_pose(
    const Eigen::Matrix4d & source, const Eigen::Matrix4d & projected,
    const std::array<float, POSE_DIM> & model_pose)
  {
    return scene_input_vjp::trace_pose(source, projected, model_pose);
  }
};

}  // namespace autoware::ml_planner::preprocess

#endif  // T4SCENE_ML_PLANNER__SCENE_INPUT_VJP_IMPL_HPP_
