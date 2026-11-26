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

#include "../src/preprocessing/map_vjp.hpp"
#include "autoware/ml_planner/preprocessing/items/map.hpp"

#include <Eigen/Core>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/LineString.h>
#include <lanelet2_core/primitives/Polygon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace autoware::ml_planner::test
{
namespace
{
using preprocess::LaneSegmentContext;
using preprocess::MapVjpTape;
using preprocess::TensorCotangents;
using preprocess::TensorMap;

lanelet::Points3d points(const std::vector<Eigen::Vector3d> & xyz)
{
  lanelet::Points3d result;
  for (const auto & p : xyz) {
    result.emplace_back(lanelet::utils::getId(), p.x(), p.y(), p.z());
  }
  return result;
}

lanelet::Lanelet make_lane(Eigen::Vector3d start, Eigen::Vector3d end)
{
  const Eigen::Vector3d offset(0.0, 1.6, 0.0);
  lanelet::Lanelet lane(
    lanelet::utils::getId(),
    lanelet::LineString3d(lanelet::utils::getId(), points({start + offset, end + offset})),
    lanelet::LineString3d(lanelet::utils::getId(), points({start - offset, end - offset})));
  lane.setAttribute("subtype", "road");
  return lane;
}

struct MapExample
{
  std::vector<int64_t> route;
  LaneSegmentContext context;
  std::vector<int64_t> lanes;

  explicit MapExample(const lanelet::LaneletMapPtr & map, const std::array<lanelet::Id, 2> ids)
  : context(map)
  {
    for (auto id : ids) {
      for (auto index : context.get_lanelet_id_to_array_index().at(id)) {
        route.push_back(index);
      }
    }
    lanes = context.select_lane_segment_indices(Eigen::Matrix4d::Identity(), 5);
  }
};

MapExample map_example()
{
  auto first = make_lane({-12.3, 1.8, 0.4}, {8.4, 3.9, 0.8});
  auto second = make_lane({9.7, 4.7, 0.7}, {21.9, 8.8, 1.3});
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(first);
  map->add(second);

  lanelet::Polygon3d intersection(
    lanelet::utils::getId(), points({{1.0, 1.7, 1.1}, {4.5, -2.0, 0.6}, {9.3, 5.3, 0.9}}));
  intersection.setAttribute("type", "intersection_area");
  map->add(intersection);

  lanelet::LineString3d stop(
    lanelet::utils::getId(), points({{5.4, 1.8, 0.3}, {5.8, 5.8, 0.9}}));
  stop.setAttribute("type", "stop_line");
  map->add(stop);

  lanelet::LineString3d border(
    lanelet::utils::getId(), points({{-9.3, 3.1, 1.4}, {0.7, 6.2, 0.6}, {15.2, 8.9, 0.8}}));
  border.setAttribute("type", "road_border");
  map->add(border);
  return MapExample(map, {first.id(), second.id()});
}

TensorMap features(
  const MapExample & example, const Eigen::Matrix4d & transform, MapVjpTape * trace = nullptr)
{
  const auto & ctx = example.context;
  return {
    {"lanes", std::get<0>(ctx.create_tensor_data_from_indices(transform, example.lanes, 5, trace))},
    {"route_waypoints",
     ctx.create_route_waypoint_tensor(transform, example.route, 18, 2.83, trace)},
    {"intersection_area", ctx.create_intersection_area_tensor(transform, trace)},
    {"stop_lines", ctx.create_stop_line_tensor(transform, trace)},
    {"road_borders", ctx.create_road_border_tensor(transform, trace)},
  };
}

double dot(
  const xt::xarray<float> & tensor, const std::vector<float> & weight, const std::string & name,
  const bool normalize)
{
  double result = 0.0;
  for (size_t i = 0; i < weight.size(); ++i) {
    const bool coordinates = name != "route_waypoints" || i % POSE_DIM < 2;
    const float value = normalize && coordinates ? tensor[i] / POSITION_SCALE : tensor[i];
    result += static_cast<double>(value) * static_cast<double>(weight[i]);
  }
  return result;
}

}  // namespace

TEST(MapVjpTest, MatchesFiniteDifferencesForEachSelectedGeometryOutput)
{
  const auto example = map_example();
  ASSERT_EQ(example.lanes.size(), 2u);

  Eigen::Matrix4d transform;
  transform << 0.984, -0.203, 0.072, -0.465, 0.197, 0.964, 0.151, 0.827, 0, 0, 1, 0, 0, 0, 0,
    1;
  for (const double forward_offset : {0.0, 16.0}) {
    // Interior ego projection, then projection clamped to the first point.
    transform(0, 3) = -0.465 + forward_offset;
    MapVjpTape trace;
    const auto nominal = features(example, transform, &trace);
    const auto inference = features(example, transform);
    for (const auto & [name, tensor] : nominal) {
      SCOPED_TRACE(name);
      EXPECT_TRUE(std::equal(tensor.cbegin(), tensor.cend(), inference.at(name).cbegin()));
      std::vector<float> weight(tensor.size());
      for (size_t i = 0; i < weight.size(); ++i) {
        weight[i] = 0.12 * std::sin(static_cast<double>(i + 1));
      }
      for (const bool normalize : {false, true}) {
        const auto analytic = trace.backward({{name, {weight.data(), weight.size()}}}, normalize);
        EXPECT_GT(analytic.norm(), 0.0);
        EXPECT_TRUE(analytic.bottomRows<2>().isZero());
        constexpr double epsilon = 1e-3;
        for (int row = 0; row < 2; ++row) {
          for (int col = 0; col < 4; ++col) {
            Eigen::Matrix4d lower = transform;
            Eigen::Matrix4d upper = transform;
            lower(row, col) -= epsilon;
            upper(row, col) += epsilon;
            const double numerical =
              (dot(features(example, upper).at(name), weight, name, normalize) -
               dot(features(example, lower).at(name), weight, name, normalize)) /
              (2.0 * epsilon);
            EXPECT_NEAR(analytic(row, col), numerical, 0.002)
              << "map_to_ego[" << row << ", " << col << "] normalize=" << normalize
              << " waypoints clamped=" << (forward_offset != 0.0);
          }
        }
      }
    }
  }
}

TEST(MapVjpTest, RejectsMalformedCotangent)
{
  const auto example = map_example();
  MapVjpTape trace;
  features(example, Eigen::Matrix4d::Identity(), &trace);
  const float one = 1.0f;
  EXPECT_THROW(trace.backward({{"lanes", {&one, 1}}}, false), std::invalid_argument);
}

}  // namespace autoware::ml_planner::test
