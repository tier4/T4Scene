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

#include "autoware/ml_planner/preprocessing/scene_input_builder.hpp"
#include "autoware/ml_planner/preprocessing/scene_input_vjp.hpp"

#include <t4_scene/protobuf/maps.hpp>
#include <t4_scene/protobuf/messages.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autoware::ml_planner::preprocess
{
namespace py = pybind11;
namespace pb = t4scene::protobuf;
namespace
{
template <typename T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

bool same_shape(const py::array & array, const std::vector<uint64_t> & shape)
{
  return static_cast<size_t>(array.ndim()) == shape.size() &&
         std::equal(shape.begin(), shape.end(), array.shape(), [](uint64_t a, py::ssize_t b) {
           return b >= 0 && a == static_cast<uint64_t>(b);
         });
}

std::optional<t4scene::Array<double>> ego_column(
  const py::handle value, const std::vector<uint64_t> & shape)
{
  if (value.is_none()) {
    return std::nullopt;
  }
  const auto pair = py::cast<py::tuple>(value);
  if (pair.size() != 2) {
    throw std::invalid_argument("An ego column needs numeric data and an optional mask");
  }
  const auto array = py::cast<CArray<double>>(pair[0]);
  if (!same_shape(array, shape)) {
    throw std::invalid_argument("Live ego column does not match the prepared window shape");
  }

  // The binding releases the GIL and the native builder can retain features for
  // backward. Never borrow Python-owned (potentially mutable) tensor storage.
  t4scene::Array<double> owned(shape);
  std::copy_n(array.data(), array.size(), owned.mutable_data());
  if (!pair[1].is_none()) {
    const auto mask = py::cast<CArray<uint8_t>>(pair[1]);
    if (!same_shape(mask, shape)) {
      throw std::invalid_argument("Live ego mask does not match its column shape");
    }
    owned.set_mask(std::vector<uint8_t>(mask.data(), mask.data() + mask.size()));
  }
  return owned;
}

py::array_t<double> matrix_to_numpy(const Eigen::Matrix4d & value)
{
  py::array_t<double> result({py::ssize_t{4}, py::ssize_t{4}});
  auto matrix = result.mutable_unchecked<2>();
  for (Eigen::Index row = 0; row < 4; ++row) {
    for (Eigen::Index column = 0; column < 4; ++column) {
      matrix(row, column) = value(row, column);
    }
  }
  return result;
}

py::dict result_to_numpy(const SceneInputBuilderOutput & output)
{
  py::dict tensors;
  for (const auto & [name, tensor] : output.tensors) {
    const std::vector<py::ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
    py::array_t<float> array(shape);
    std::copy_n(tensor.data(), tensor.size(), array.mutable_data());
    tensors[py::str(name)] = std::move(array);
  }
  py::dict result;
  result["tensors"] = std::move(tensors);
  result["selected_track_ids"] = py::cast(output.selected_track_ids);
  result["ego_to_map"] = matrix_to_numpy(output.ego_to_map);
  return result;
}

py::array_t<double> gradient_to_numpy(const std::vector<double> & gradient)
{
  py::array_t<double> array(static_cast<py::ssize_t>(gradient.size()));
  std::copy(gradient.begin(), gradient.end(), array.mutable_data());
  return array;
}

py::tuple backward(
  const SceneInputTape & tape, const py::dict & tensor_cotangents,
  const py::object & matrix_cotangent)
{
  TensorCotangents views;
  std::vector<CArray<float>> arrays;
  arrays.reserve(tensor_cotangents.size());
  for (const auto & item : tensor_cotangents) {
    const auto & array = arrays.emplace_back(py::cast<CArray<float>>(item.second));
    views.emplace(
      py::cast<std::string>(item.first),
      TensorCotangent{array.data(), static_cast<size_t>(array.size())});
  }
  Eigen::Matrix4d matrix = Eigen::Matrix4d::Zero();
  if (!matrix_cotangent.is_none()) {
    const auto values = py::cast<CArray<double>>(matrix_cotangent);
    if (!same_shape(values, {4, 4})) {
      throw std::invalid_argument("ego_to_map gradient must have shape [4, 4]");
    }
    matrix = Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(values.data());
  }

  const auto gradients = [&] {
    const py::gil_scoped_release release;
    return tape.backward(views, matrix);
  }();
  return py::make_tuple(
    gradient_to_numpy(gradients.poses_3d), gradient_to_numpy(gradients.velocities_3d),
    gradient_to_numpy(gradients.angular_velocities_3d),
    gradient_to_numpy(gradients.tire_steering_angles));
}

SceneInputBuilderResult build_raw(
  const t4scene::T4Scene & scene, const LaneSegmentContext & map_context,
  TrafficLightFuture traffic_light_future, double traffic_light_timeout_s, bool normalize)
{
  auto result =
    build_scene_input(scene, map_context, traffic_light_future, traffic_light_timeout_s);
  if (result && normalize) {
    normalize_input_data(result->tensors);
  }
  return result;
}

py::dict raw_result_to_numpy(const SceneInputBuilderResult & result)
{
  if (!result) {
    throw std::invalid_argument(result.error());
  }
  return result_to_numpy(*result);
}

t4scene::T4Scene decode_scene(const std::string & bytes, const std::string & map_sha256)
{
  const auto message = pb::parse<pb::T4Scene>(bytes);
  if (!message.has_map() || message.map().sha256() != map_sha256) {
    throw std::invalid_argument("Scene does not reference the builder's map resource");
  }
  return pb::from_proto(message);
}

class PreparedScene
{
public:
  PreparedScene(t4scene::T4Scene scene, std::shared_ptr<const LaneSegmentContext> map_context)
  : scene_(std::move(scene)), map_context_(std::move(map_context))
  {
    if (!scene_.ego) {
      throw std::invalid_argument("T4Scene requires ego history");
    }
    const auto & ego = *scene_.ego;
    if (
      ego.poses_3d || ego.velocities_3d || ego.angular_velocities_3d || ego.tire_steering_angles) {
      throw std::invalid_argument("Prepared Scene must not contain live ego columns");
    }
  }

  py::object build_ego(
    const py::tuple & columns, TrafficLightFuture traffic_light_future,
    double traffic_light_timeout_s, bool normalize, bool trace) const
  {
    if (columns.size() != 4) {
      throw std::invalid_argument("Expected four live ego columns");
    }
    auto scene = scene_;
    const uint64_t frames = scene.size();
    scene.ego->poses_3d = ego_column(columns[0], {frames, 4, 4});
    scene.ego->velocities_3d = ego_column(columns[1], {frames, 3});
    scene.ego->angular_velocities_3d = ego_column(columns[2], {frames, 3});
    scene.ego->tire_steering_angles = ego_column(columns[3], {frames});
    if (!trace) {
      const auto result = [&] {
        const py::gil_scoped_release release;
        return build_raw(
          scene, *map_context_, traffic_light_future, traffic_light_timeout_s, normalize);
      }();
      return raw_result_to_numpy(result);
    }
    auto traced = [&] {
      const py::gil_scoped_release release;
      return build_scene_input_with_trace(
        scene, *map_context_, traffic_light_future, traffic_light_timeout_s, normalize);
    }();
    if (!traced) {
      throw std::invalid_argument(traced.error());
    }
    return py::make_tuple(result_to_numpy(traced->output), py::cast(std::move(traced->tape)));
  }

private:
  t4scene::T4Scene scene_;
  std::shared_ptr<const LaneSegmentContext> map_context_;
};

class SceneInputBuilder
{
public:
  explicit SceneInputBuilder(const py::bytes & map_resource)
  {
    const auto bytes = std::string(map_resource);
    const py::gil_scoped_release release;
    const auto resource = pb::parse<pb::MapResource>(bytes);
    map_context_ = build_map_context(pb::decode_map(resource));
    map_sha256_ = resource.sha256();
  }

  py::dict build(
    const py::bytes & scene, TrafficLightFuture traffic_light_future,
    double traffic_light_timeout_s, bool normalize) const
  {
    const auto bytes = std::string(scene);
    const auto output = [&] {
      const py::gil_scoped_release release;
      return build_raw(
        decode_scene(bytes, map_sha256_), *map_context_, traffic_light_future,
        traffic_light_timeout_s, normalize);
    }();
    return raw_result_to_numpy(output);
  }

  PreparedScene prepare_scene(const py::bytes & scene) const
  {
    const auto bytes = std::string(scene);
    const py::gil_scoped_release release;
    return PreparedScene(decode_scene(bytes, map_sha256_), map_context_);
  }

private:
  std::string map_sha256_;
  std::shared_ptr<const LaneSegmentContext> map_context_;
};
}  // namespace

PYBIND11_MODULE(_t4scene_ml_planner_native, module)
{
  module.doc() = "Native ML-Planner input features and optional ego-column VJP";
  py::enum_<TrafficLightFuture>(module, "TrafficLightFuture")
    .value("INFER", TrafficLightFuture::Infer)
    .value("RECORDED", TrafficLightFuture::Recorded);
  py::class_<SceneInputTape>(module, "_SceneInputTape")
    .def("backward", backward, py::arg("tensors"), py::arg("ego_to_map") = py::none());
  py::class_<PreparedScene>(module, "_PreparedScene")
    .def(
      "build_ego", &PreparedScene::build_ego, py::arg("columns"), py::arg("traffic_light_future"),
      py::arg("traffic_light_timeout_s"), py::arg("normalize"), py::kw_only(),
      py::arg("trace") = false);
  py::class_<SceneInputBuilder>(module, "SceneInputBuilder")
    .def(py::init<const py::bytes &>(), py::arg("map_resource"))
    .def(
      "build", &SceneInputBuilder::build, py::arg("scene"),
      py::arg("traffic_light_future") = TrafficLightFuture::Infer,
      py::arg("traffic_light_timeout_s") = 0.2, py::arg("normalize") = false)
    .def("prepare_scene", &SceneInputBuilder::prepare_scene, py::arg("scene"));
}
}  // namespace autoware::ml_planner::preprocess
