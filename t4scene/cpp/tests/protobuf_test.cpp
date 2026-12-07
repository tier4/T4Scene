#include "t4_scene/protobuf/arrays.hpp"
#include "t4_scene/protobuf/messages.hpp"
#include "t4_scene/protobuf/model_data.hpp"
#include "t4_scene/protobuf/plans.hpp"
#include "t4_scene/protobuf/routes.hpp"
#include "t4_scene/protobuf/scene.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
using namespace t4scene::protobuf;
using t4scene::Float16;
template <typename T> wire::NumericArray rewrite(const wire::NumericArray &a) {
  ArrayView<T> view(a);
  std::vector<T> values(view.size());
  std::vector<uint8_t> mask(view.size());
  for (size_t i = 0; i < view.size(); ++i) {
    mask[i] = view.masked(i);
    if (!mask[i])
      values[i] = view.at(i);
  }
  return to_array(values, {a.shape().begin(), a.shape().end()},
                  a.has_mask() ? &mask : nullptr);
}

void check_map_alignment_roundtrip() {
  t4scene::T4Scene scene;
  scene.timestamps_ns = t4scene::Array<int64_t>::from_values({1}, {1});
  scene.global_origin_3d = t4scene::Transform3D{
      0, -1, 0, 1'000'000, 1, 0, 0, 2'000'000, 0, 0, 1, 3, 0, 0, 0, 1};
  scene.map.emplace();
  scene.map->sha256 = std::string(64, '0');
  scene.map->scope = t4scene::MapScope::Full;
  scene.map->has_elevation = true;
  scene.map->global_origin_3d =
      t4scene::Transform3D{-1, 0, 0, 1'000'010, 0,    -1, 0, 2'000'004,
                           0,  0, 1, 0,         1e-9, 0,  0, 1.00001};
  scene.validate();

  const t4scene::Transform3D expected{0, -1, 0, 4,  1, 0, 0, -10,
                                      0, 0,  1, -3, 0, 0, 0, 1};
  require(t4scene::map_to_scene(scene) == expected,
          "map alignment must use the rigid rotation and translation blocks");
  require(t4scene::map_to_scene(scene.current_frame()) == expected,
          "frame map alignment must match Scene map alignment");
  const auto restored =
      from_proto(parse<wire::T4Scene>(serialize(to_proto(scene))));
  require(t4scene::map_to_scene(restored) == expected,
          "map alignment must survive a Protobuf round trip");

  scene.map->global_origin_3d.reset();
  scene.map->global_origin =
      t4scene::Pose2D{1'000'010, 2'000'004, std::acos(-1.)};
  const auto planar = t4scene::map_to_scene(scene);
  for (size_t i = 0; i < planar.size(); ++i)
    require(
        std::abs(planar[i] - expected[i]) < 1e-14,
        "planar map registration must produce the same rigid map alignment");
}

void check_reanchor_roundtrip() {
  using t4scene::Array;
  using t4scene::Transform3D;
  const double x = 1e15, y = 2e15, yaw = 0.7;
  const double c = std::cos(yaw), s = std::sin(yaw);
  t4scene::T4Scene scene;
  scene.timestamps_ns = Array<int64_t>::from_values({0, 1}, {2});
  scene.global_origin_3d =
      Transform3D{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1e-9, 0, 0, 1};
  const Transform3D goal{1, 0, 0, x, 0, 1, 0, y + 1, 0, 0, 1, 4, 1e-9, 0, 0, 1};
  std::vector<double> goals(goal.begin(), goal.end());
  goals.resize(32);
  scene.goal_poses_3d = Array<double>::from_values(std::move(goals), {2, 4, 4});
  std::vector<uint8_t> goal_mask(32, 0);
  std::fill_n(goal_mask.begin() + 16, 16, 1);
  scene.goal_poses_3d->set_mask(std::move(goal_mask));
  const Transform3D start{0, -1, 0, x - 5, 1, 0, 0, y,
                          0, 0,  1, 0.5,   0, 0, 0, 1};
  std::vector<double> starts(start.begin(), start.end());
  starts.resize(32);
  scene.start_poses_3d =
      Array<double>::from_values(std::move(starts), {2, 4, 4});
  std::vector<uint8_t> start_mask(32, 0);
  std::fill_n(start_mask.begin() + 16, 16, 1);
  scene.start_poses_3d->set_mask(std::move(start_mask));

  auto &ego = scene.ego.emplace();
  const Transform3D ego_pose{1, 0, 0, x, 0, 1, 0, y + 1,
                             0, 0, 1, 0, 0, 0, 0, 1};
  std::vector<double> poses(ego_pose.begin(), ego_pose.end());
  poses.insert(poses.end(), ego_pose.begin(), ego_pose.end());
  ego.poses_3d = Array<double>::from_values(std::move(poses), {2, 4, 4});
  std::vector<uint8_t> ego_mask(32, 0);
  ego_mask[11] = ego_mask[15] = 1;
  ego.poses_3d->set_mask(std::move(ego_mask));
  ego.position_covariances_3d = Array<double>::from_values(
      {0.09, 0.02, 0, 0.02, 0.04, 0, 0, 0, 0.25, 0, 0, 0, 0, 0, 0, 0, 0, 0},
      {2, 3, 3});
  std::vector<uint8_t> covariance_mask(18, 0);
  std::fill_n(covariance_mask.begin() + 9, 9, 1);
  ego.position_covariances_3d->set_mask(std::move(covariance_mask));

  auto &annotations = scene.annotations.emplace();
  annotations.available = Array<bool>::from_values({true, false}, {2});
  annotations.polygon_offsets = Array<int64_t>::from_values({0, 1, 1}, {3});
  auto &polygon = annotations.values.polygons.emplace();
  polygon.positions = Array<double>::from_values({x, y + 1, 4}, {1, 3});
  polygon.vertices =
      Array<double>::from_values({x, y, x + 1, y, x, y + 1}, {3, 2});
  polygon.offsets = Array<int64_t>::from_values({0, 3}, {2});
  polygon.footprint_available = Array<bool>::from_values({true}, {1});
  scene.validate();

  const auto local = scene.reanchor(t4scene::Pose2D{x, y, yaw});
  const auto check_offset = [s, c](double dx, double dy) {
    require(std::abs(dx - s) < 1e-12 && std::abs(dy - c) < 1e-12,
            "reanchor must preserve the rotated one-metre offset");
  };
  const auto local_frame = local.current_frame();
  check_offset(local_frame.goal_pose_3d->at(3),
               local_frame.goal_pose_3d->at(7));
  check_offset(local_frame.ego_status->ego_pose_3d->at(3),
               local_frame.ego_status->ego_pose_3d->at(7));
  const auto &local_polygon = *local_frame.annotations->polygons;
  check_offset(local_polygon.positions->at(0), local_polygon.positions->at(1));
  check_offset(local_polygon.vertices->at(4), local_polygon.vertices->at(5));
  require(local_frame.goal_pose_3d->at(12) == 0,
          "reanchored goal must have a canonical bottom row");
  require(local.global_origin_3d->at(15) == 1,
          "reanchored registration must have a canonical bottom row");
  const auto restored =
      from_proto(parse<wire::T4Scene>(serialize(to_proto(local))));
  require(restored.global_origin_3d == local.global_origin_3d &&
              restored.current_frame().goal_pose_3d->at(0) == c &&
              !restored.frame_at(1).goal_pose_3d &&
              restored.ego->poses_3d->masked(11) &&
              restored.ego->poses_3d->masked(15),
          "reanchored rigid transforms and their masks must survive Protobuf");
  const auto wire_start = restored.current_frame().start_pose_3d;
  const auto local_start = local_frame.start_pose_3d;
  require(wire_start && wire_start->at(3) == local_start->at(3) &&
              wire_start->at(7) == local_start->at(7) &&
              wire_start->at(11) == 0.5 && !restored.frame_at(1).start_pose_3d,
          "a route start pose and its missing row must survive Protobuf");
  const auto wire_covariance =
      restored.current_frame().ego_status->position_covariance_3d;
  const auto &local_covariance = *local.ego->position_covariances_3d;
  require(wire_covariance && wire_covariance->at(0) == local_covariance.at(0) &&
              wire_covariance->at(1) == local_covariance.at(1) &&
              wire_covariance->at(8) == 0.25 &&
              restored.ego->position_covariances_3d->masked(9) &&
              restored.ego->position_covariances_3d->masked(17),
          "a position covariance and its missing row must survive Protobuf");
}

void check_plan_roundtrip() {
  t4scene::EgoPlans plans;
  plans.source = t4scene::PlanSource{
      "planner", "1.2", "lists/2026-12/train", {"ego", "map"}, 25};
  plans.plans.push_back(
      {"drive/0001", 1100, 100,
       t4scene::Array<double>::from_values({1, 0, 0, 2, 0.5, 0.1}, {1, 2, 3}),
       t4scene::Array<double>::from_values({0.9}, {1})});
  plans.plans.push_back(
      {"drive/0002", 5000, 250,
       t4scene::Array<double>::from_values({1, 0, 0}, {1, 1, 3})});
  plans.plans[0].turn_indicator = 3;
  plans.plans[0].scene_sha256 = std::string(64, 'b');
  auto message = parse<wire::EgoPlans>(serialize(to_proto(plans)));
  const auto restored = from_proto(message);
  message.Clear(); // Decoded arrays must not depend on the message lifetime.
  require(restored.plans.size() == 2 && restored.source &&
              restored.source->name == "planner" &&
              restored.source->revision == "1.2" &&
              restored.source->training_data == "lists/2026-12/train" &&
              restored.source->inputs ==
                  std::vector<std::string>{"ego", "map"} &&
              restored.source->parameters == uint64_t{25},
          "plans keep their source and count");
  const auto &first = restored.plans[0];
  require(first.scene_id == "drive/0001" && first.timestamp_ns == 1100 &&
              first.interval_ns == 100 && first.poses.at(4) == 0.5 &&
              first.scores && first.scores->at(0) == 0.9,
          "plan fields round-trip");
  require(first.turn_indicator == 3, "the turn decision round-trips");
  require(restored.plans[0].scene_sha256 == std::string(64, 'b'),
          "the Scene digest round-trips");
  require(!restored.plans[1].scores && !restored.plans[1].turn_indicator &&
              !restored.plans[1].scene_sha256,
          "absent optional plan fields stay absent");
  require(!from_proto(to_proto(t4scene::EgoPlans{})).source,
          "an absent source stays absent");
  const auto named = from_proto(
      to_proto(t4scene::EgoPlans{{}, t4scene::PlanSource{"planner"}}));
  require(named.source && !named.source->revision &&
              !named.source->training_data && named.source->inputs.empty() &&
              !named.source->parameters,
          "a source states only what it was given");

  const auto rejected = [](const auto &wire_message) {
    try {
      from_proto(wire_message);
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  const auto valid = to_proto(plans.plans[0]);
  auto missing = valid;
  missing.clear_poses();
  auto narrow = valid;
  *narrow.mutable_poses() = to_array<float>({1, 0, 0, 2, 0.5, 0.1}, {1, 2, 3});
  auto unset = valid;
  unset.set_interval_ns(0);
  auto indicator = valid;
  indicator.set_turn_indicator(5);
  auto digest = valid;
  digest.set_scene_sha256("not a digest");
  wire::EgoPlans twice;
  *twice.add_plans() = valid;
  *twice.add_plans() = valid;
  wire::EgoPlans unknown_input;
  unknown_input.mutable_source()->set_name("planner");
  unknown_input.mutable_source()->add_inputs("radar");
  require(rejected(missing) && rejected(narrow) && rejected(unset) &&
              rejected(indicator) && rejected(digest) && rejected(twice) &&
              rejected(unknown_input),
          "invalid plan wires are rejected");
}

int main(int argc, char **argv) {
  try {
    if (argc == 4 && std::string(argv[1]) == "scene") {
      std::ifstream input(argv[2], std::ios::binary);
      const std::string bytes((std::istreambuf_iterator<char>(input)), {});
      auto scene = parse<wire::T4Scene>(bytes);
      const auto times = ArrayView<int64_t>(scene.timestamps_ns());
      require(times.size() > 0, "missing timestamps");
      (void)route_at(scene, size_t(scene.current_index()));
      if (scene.has_model_data())
        validate_model_data(scene.model_data());
      scene.mutable_scene_metadata()->set_scene_id("cpp-produced");
      auto &entries = *scene.mutable_model_data()->mutable_entries();
      entries["cpp_text"].set_text("C++ → Python");
      std::vector<uint8_t> missing{0, 1};
      *entries["cpp_tensor"].mutable_tensor() =
          to_array<double>({2.5, 0.}, {2}, &missing);
      std::ofstream(argv[3], std::ios::binary) << serialize(scene);
      return 0;
    }
    if (argc == 3) {
      std::ifstream input(argv[1], std::ios::binary);
      const std::string bytes((std::istreambuf_iterator<char>(input)), {});
      const auto a = parse<wire::NumericArray>(bytes);
      wire::NumericArray out;
      switch (a.dtype()) {
      case wire::NumericArray::BOOL:
        out = rewrite<bool>(a);
        break;
      case wire::NumericArray::INT8:
        out = rewrite<int8_t>(a);
        break;
      case wire::NumericArray::INT16:
        out = rewrite<int16_t>(a);
        break;
      case wire::NumericArray::INT32:
        out = rewrite<int32_t>(a);
        break;
      case wire::NumericArray::INT64:
        out = rewrite<int64_t>(a);
        break;
      case wire::NumericArray::UINT8:
        out = rewrite<uint8_t>(a);
        break;
      case wire::NumericArray::UINT16:
        out = rewrite<uint16_t>(a);
        break;
      case wire::NumericArray::UINT32:
        out = rewrite<uint32_t>(a);
        break;
      case wire::NumericArray::UINT64:
        out = rewrite<uint64_t>(a);
        break;
      case wire::NumericArray::FLOAT16:
        out = rewrite<Float16>(a);
        break;
      case wire::NumericArray::FLOAT32:
        out = rewrite<float>(a);
        break;
      case wire::NumericArray::FLOAT64:
        out = rewrite<double>(a);
        break;
      default:
        throw std::invalid_argument("unsupported dtype");
      }
      std::ofstream(argv[2], std::ios::binary) << serialize(out);
      return 0;
    }
    auto a = to_array<int64_t>({1234567890123456789LL, -42}, {2});
    require(ArrayView<int64_t>(parse<wire::NumericArray>(serialize(a))).at(0) ==
                1234567890123456789LL,
            "integer roundtrip");
    std::vector<uint8_t> mask{0, 1};
    auto b = to_array<double>({1.25, 9.0}, {2}, &mask);
    require(ArrayView<double>(b).masked(1), "mask roundtrip");
    bool rejected = false;
    try {
      ArrayView<float> wrong(b);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "dtype must be checked");
    b.set_mask("xx");
    rejected = false;
    try {
      ArrayView<double> wrong(b);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "mask must be checked");
    require(ArrayView<bool>(to_array<bool>({true, false}, {2})).at(0),
            "bool roundtrip");
    require(ArrayView<Float16>(to_array<Float16>({{0x3c00}}, {1})).at(0).bits ==
                0x3c00,
            "half roundtrip");
    wire::T4Scene routes;
    *routes.mutable_timestamps_ns() = to_array<int64_t>({0, 10, 20}, {3});
    auto *initial = routes.mutable_routes()->add_rows();
    initial->set_timestamp_ns(0);
    auto *segment = initial->add_segments();
    segment->add_lane_ids(20);
    segment->set_preferred_lane_id(20);
    auto *empty = routes.mutable_routes()->add_rows();
    empty->set_timestamp_ns(20);
    *routes.mutable_routes()->mutable_indices() =
        to_array<int64_t>({0, 0, 1}, {3});
    require(route_at(routes, 0) == route_at(routes, 1), "held route is shared");
    require(route_at(routes, 1)->segments(0).preferred_lane_id() == 20,
            "active route selected");
    require(route_at(routes, 2)->segments_size() == 0, "empty route retained");
    *routes.mutable_routes()->mutable_indices() =
        to_array<int64_t>({0, 0, -1}, {3});
    require(route_at(routes, 2) == nullptr, "unavailable route retained");
    *routes.mutable_routes()->mutable_indices() =
        to_array<int64_t>({0, 2, -1}, {3});
    rejected = false;
    try {
      route_at(routes, 1);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "out-of-range route indices rejected");
    check_map_alignment_roundtrip();
    check_reanchor_roundtrip();
    check_plan_roundtrip();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
