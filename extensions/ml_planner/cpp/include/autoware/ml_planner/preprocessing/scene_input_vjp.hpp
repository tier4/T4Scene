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

#ifndef AUTOWARE__ML_PLANNER__PREPROCESSING__SCENE_INPUT_VJP_HPP_
#define AUTOWARE__ML_PLANNER__PREPROCESSING__SCENE_INPUT_VJP_HPP_

#include "autoware/ml_planner/preprocessing/scene_input_builder.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace autoware::ml_planner::preprocess
{

struct TensorCotangent
{
  const float * data{};
  std::size_t size{};
};

/// A missing tensor cotangent is treated as zero. Supplied arrays must be contiguous, flat
/// views in the forward tensor's row-major order and remain valid until backward returns.
using TensorCotangents = std::unordered_map<std::string, TensorCotangent>;

struct EgoInputCotangents
{
  std::vector<double> poses_3d;
  std::vector<double> velocities_3d;
  std::vector<double> angular_velocities_3d;
  std::vector<double> tire_steering_angles;
};

/// Optional CPU training interface. Not linked by the online library.
class SceneInputTape
{
public:
  struct Impl;
  explicit SceneInputTape(std::unique_ptr<Impl> impl);
  ~SceneInputTape();

  /// Gradients have the full input column extents, flattened in row-major order. Missing
  /// input columns return empty vectors. Masked rows and discrete selection receive no VJP.
  EgoInputCotangents backward(
    const TensorCotangents & cotangents,
    const Eigen::Matrix4d & ego_to_map_cotangent = Eigen::Matrix4d::Zero()) const;

private:
  std::unique_ptr<const Impl> impl_;
};

struct TracedSceneInput
{
  SceneInputBuilderOutput output;
  std::unique_ptr<SceneInputTape> tape;
};

/// Run the same adapter once, recording only the intermediates needed to differentiate the
/// continuous features with respect to ego pose, velocity, angular velocity, and steering.
tl::expected<TracedSceneInput, std::string> build_scene_input_with_trace(
  const t4scene::T4Scene & scene, const LaneSegmentContext & map_context,
  TrafficLightFuture traffic_light_future, double traffic_light_timeout_s, bool normalize);

}  // namespace autoware::ml_planner::preprocess

#endif  // AUTOWARE__ML_PLANNER__PREPROCESSING__SCENE_INPUT_VJP_HPP_
