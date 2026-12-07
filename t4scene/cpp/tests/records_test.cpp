// Usage scenarios for independently owned, shared and borrowed Scene data.
#include <algorithm>
#include <functional>
#include <iostream>
#include <limits>
#include <t4_scene/plan.hpp>
#include <t4_scene/requirements.hpp>
#include <t4_scene/scene.hpp>
#include <t4_scene/tag_set.hpp>

using namespace t4scene;
namespace {
void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <typename Exception, typename Function>
void rejects(Function function) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error("operation should have rejected invalid input");
}

void shared_arrays_require_explicit_copy_for_writes() {
  auto array = Array<double>::from_values({1, 2, 3, 4, 5, 6}, {2, 3});
  check(array.is_writable(), "new array must be writable");
  auto shared = array;
  rejects<std::logic_error>([&] { array.set(0, 99); });
  auto row = shared.row(1);
  check(row.data() == array.data() + 3 &&
            row.shape() == std::vector<uint64_t>{3},
        "row must retain its selected storage");
  rejects<std::logic_error>([&] { row.mutable_data(); });
  auto edited = row.clone();
  edited.set(0, 40);
  check(row.at(0) == 4 && edited.at(0) == 40, "clone must isolate edits");
  shared.set_mask({0, 1, 0, 0, 0, 0});
  check(!shared.get(1) && array.at(1) == 2,
        "replacing a mask must not alter another handle");
  rejects<std::invalid_argument>([&] { shared.at(1); });
  rejects<std::invalid_argument>([&] { shared.set_mask({2, 0, 0, 0, 0, 0}); });
  auto masked = shared.clone();
  masked.set(1, 22);
  check(!masked.get(1), "writing a value must not silently clear its mask");
  masked.clear_mask();
  check(masked.at(1) == 22 && shared.masked(1),
        "mask edits must stay independent");
  rejects<std::out_of_range>([&] { array.row(2); });
  rejects<std::out_of_range>([&] { array.get(6); });
}

void scalar_empty_and_external_arrays_preserve_their_meanings() {
  Array<bool> empty({0, 3});
  empty.set_mask({});
  check(empty.clone().has_mask(), "present empty mask must stay present");
  check(empty.slice_rows(0, 0).size() == 0,
        "empty row slice must remain empty");
  Array<int32_t> zero_width({3, 0});
  check(zero_width.row(2).shape() == std::vector<uint64_t>{0},
        "empty row retains its trailing shape");
  auto nested = Array<int32_t>::from_values({1, 2, 3}, {3});
  nested.set_mask({0, 0, 1});
  auto last = nested.slice_rows(1, 2).row(1);
  check(last.shape().empty() && last.masked(0) &&
            last.data() == nested.data() + 2,
        "nested scalar view retains its data and mask offsets");
  Array<bool> scalar(std::vector<uint64_t>{});
  scalar.set(0, true);
  check(scalar.at(0), "empty shape denotes a scalar");
  rejects<std::out_of_range>([&] { scalar.row(0); });
  rejects<std::overflow_error>([] { Array<double> bad({uint64_t(-1), 2}); });
  rejects<std::invalid_argument>([] { Array<double>::from_values({1}, {2}); });
  auto owner = std::make_shared<std::vector<float>>(
      std::initializer_list<float>{1, 2, 3});
  auto borrowed = Array<float>::borrow(owner, owner->data(), {3});
  owner.reset();
  check(borrowed.at(2) == 3, "borrow must retain its external owner");
  rejects<std::logic_error>([&] { borrowed.mutable_data(); });
  rejects<std::invalid_argument>(
      [] { Array<float>::borrow({}, nullptr, {0}); });
}

T4Scene make_scene() {
  T4Scene scene;
  scene.scene_metadata.scene_id = "editable-records";
  scene.timestamps_ns = Array<int64_t>::from_values({0, 10, 20}, {3});
  scene.current_index = 1;
  scene.ego.emplace();
  scene.ego->velocities_3d =
      Array<double>::from_values({1, 2, 3, 4, 5, 6, 7, 8, 9}, {3, 3});
  scene.validate();
  return scene;
}

void consumer_requirements_check_block_and_frame_coverage() {
  const SceneRequirements req{{"lidar", "model_data"}, {"goal", "lidar"}, 1, 1};
  check(req.optional_fields() == SceneRequirements::Fields{"goal"} &&
            req.requested_fields() ==
                SceneRequirements::Fields{"goal", "lidar", "model_data"},
        "optional reads and required reads must combine");
  auto scene = make_scene();
  scene.lidar.emplace(3); // Three missing observations in a present block.
  scene.model_data.emplace();
  req.validate(scene);
  for (const auto anchor : {0, 2, 3}) {
    scene.current_index = anchor;
    rejects<std::invalid_argument>([&] { req.validate(scene); });
  }
  scene.current_index = 1;
  const SceneRequirements goal{{"goal"}};
  rejects<std::invalid_argument>([&] { goal.validate(scene); });
  scene.goal_poses_3d.emplace(std::vector<uint64_t>{3, 4, 4});
  goal.validate(scene);
  rejects<std::invalid_argument>([] { SceneRequirements{{"routes"}}; });
  rejects<std::invalid_argument>(
      [] { SceneRequirements{{}, {"goal_poses_3d"}}; });
  rejects<std::invalid_argument>([] { SceneRequirements{{}, {}, -1, 0}; });
  rejects<std::invalid_argument>([] { SceneRequirements{{}, {}, 0, -1}; });
}

void frames_and_windows_retain_arrays_without_retiming() {
  auto scene = make_scene();
  auto frame = scene.current_frame();
  check(frame.ego_status->ego_velocity_3d->at(0) == 4, "current row selection");
  check(frame.frame_index == 1, "missing source index uses local row index");
  auto window = scene.slice_time(1, 3);
  check(window.timestamps_ns.data() == scene.timestamps_ns.data() + 1,
        "window must share values");
  check(window.current_index == 0 && window.size() == 2,
        "window must rebase current index");
  scene.ego->velocities_3d->set_mask({1, 1, 1, 1, 0, 1, 0, 0, 0});
  check(!scene.frame_at(0).ego_status->ego_velocity_3d,
        "fully masked row is missing");
  check(scene.frame_at(1).ego_status->ego_velocity_3d->masked(0),
        "partial row keeps its mask");
  scene.ego->velocities_3d.reset();
  check(frame.ego_status->ego_velocity_3d->at(2) == 6,
        "frame must retain its owner");
  rejects<std::invalid_argument>([&] { scene.slice_time(2, 3); });
  rejects<std::out_of_range>([&] { scene.frame_at(3); });
  scene.model_data = ModelData{{"opaque", std::string("value")}};
  check(scene.current_frame().model_data.has_value(),
        "current frame must retain model data");
  check(!scene.frame_at(0).model_data,
        "model data is not attached to historical frames");
  rejects<std::invalid_argument>([&] { scene.slice_time(0, 3); });
}

void slice_model_data_callback() {
  auto scene = make_scene();
  std::size_t calls = 0;
  const auto slice = [&](const ModelData &payload, std::size_t start,
                         std::size_t stop) {
    ++calls;
    check(start == 1 && stop == 3, "callback received incorrect time bounds");
    check(std::get<std::string>(payload.at("opaque")) == "original",
          "incorrect input payload");
    return ModelData{{"opaque", std::string("sliced")}};
  };
  check(!scene.slice_time(1, 3, slice).model_data,
        "absent payload must stay absent");
  scene.model_data.emplace();
  const auto empty = scene.slice_time(1, 3, slice);
  check(empty.model_data && empty.model_data->empty() && calls == 0,
        "empty payload must pass through");
  scene.model_data->emplace("opaque", std::string("original"));
  rejects<std::invalid_argument>([&] { scene.slice_time(2, 3, slice); });
  const auto window = scene.slice_time(1, 3, slice);
  check(calls == 1 &&
            std::get<std::string>(window.model_data->at("opaque")) == "sliced",
        "slice must store the callback result");
  check(std::get<std::string>(scene.model_data->at("opaque")) == "original",
        "source payload changed");
  const auto dropped =
      scene.slice_time(0, 3, [](const ModelData &, std::size_t, std::size_t) {
        return std::nullopt;
      });
  check(!dropped.model_data, "full-range slice must honor explicit discard");
}

void spatial_origin_defaults_to_current_ego() {
  auto scene = make_scene();
  rejects<std::invalid_argument>([&] { scene.reanchor(); });
  std::vector<double> poses;
  for (std::size_t i = 0; i < scene.size(); ++i) {
    const Transform3D pose{0, -1, 0, 4, 1, 0, 0, 5, 0, 0, 1, 0, 0, 0, 0, 1};
    poses.insert(poses.end(), pose.begin(), pose.end());
  }
  scene.ego->poses_3d = Array<double>::from_values(poses, {3, 4, 4});
  scene.global_origin_3d =
      Transform3D{1, 0, 0, 10, 0, 1, 0, 20, 0, 0, 1, 3, 0, 0, 0, 1};
  // Selection and coordinate changes can be used while unrelated fields are
  // being edited.
  scene.routes.emplace();
  auto local = scene.reanchor();
  scene.routes.reset();
  local.routes.reset();

  const auto pose = local.ego->poses_3d->row(local.current_index);
  check(std::abs(pose.at(3)) < 1e-12 && std::abs(pose.at(7)) < 1e-12 &&
            std::abs(pose.at(0) - 1) < 1e-12,
        "default origin must use current ego axes");
  rejects<std::invalid_argument>([&] { map_to_scene(local); });
  local.map.emplace();
  rejects<std::invalid_argument>([&] { map_to_scene(local); });
  local.map->global_origin = Pose2D{14, 25, 0};
  const auto map_transform = map_to_scene(local);
  check(std::abs(map_transform[3]) < 1e-12 &&
            std::abs(map_transform[7]) < 1e-12 && map_transform[11] == -3,
        "planar map registration must compose with the reanchored Scene");
  check(map_to_scene(local.current_frame()) == map_transform &&
            map_to_scene(local.slice_time(1, 3)) == map_transform,
        "frame and slice must retain Scene registration");
  scene.model_data.emplace();
  const auto ignored = [](const ModelData &,
                          const Transform3D &) -> std::optional<ModelData> {
    throw std::runtime_error("empty payload triggered callback");
  };
  check(scene.reanchor(std::nullopt, ignored).model_data->empty(),
        "empty payload changed");
  scene.model_data->emplace("key", std::string("opaque"));
  rejects<std::invalid_argument>([&] { scene.reanchor(); });
}

void validation_distinguishes_invalid_missing_and_empty() {
  auto scene = make_scene();
  scene.ego->velocities_3d = Array<double>({3, 2});
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.ego.reset();
  scene.routes.emplace();
  scene.routes->indices = Array<int64_t>::from_values({-1, 0, -1}, {3});
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.routes->rows.emplace_back();
  scene.validate();
  check(scene.frame_at(1).route.has_value() && !scene.frame_at(0).route,
        "empty route differs from missing route");
  scene.annotations.emplace();
  scene.annotations->available =
      Array<bool>::from_values({false, true, false}, {3});
  scene.validate();
  check(scene.frame_at(1).annotations.has_value() &&
            !scene.frame_at(0).annotations,
        "empty annotation batch differs from missing batch");
  scene.annotations->box_offsets =
      Array<int64_t>::from_values({0, 0, 0, 0}, {4});
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.annotations.reset();
  scene.timestamps_ns = Array<int64_t>::from_values({0, 10, 21}, {3});
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.timestamps_ns =
      Array<int64_t>::from_values({std::numeric_limits<int64_t>::min(),
                                   std::numeric_limits<int64_t>::max()},
                                  {2});
  rejects<std::invalid_argument>([&] { scene.validate(); });
}

void goals_are_rigid_transforms_or_missing() {
  auto scene = make_scene();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  const Transform3D pose{0.6, -0.8, 0, 1, 0.8, 0.6, 0, 2,
                         0,   0,    1, 0, 0,   0,   0, 1};
  std::vector<double> goals(pose.begin(), pose.end());
  goals.insert(goals.end(), pose.begin(), pose.end());
  goals.resize(3 * pose.size(), nan);
  scene.goal_poses_3d = Array<double>::from_values(std::move(goals), {3, 4, 4});
  std::vector<uint8_t> mask(scene.goal_poses_3d->size(), 1);
  std::fill_n(mask.begin(), 2 * pose.size(), 0);
  scene.goal_poses_3d->set_mask(mask);
  scene.validate();
  {
    const auto current = scene.current_frame().goal_pose_3d;
    check(current && current->at(3) == 1 && current->at(7) == 2,
          "frame retains its goal pose");
  }
  check(!scene.frame_at(2).goal_pose_3d, "fully masked goal is unavailable");

  scene.goal_poses_3d->set(0, 0.7);
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.goal_poses_3d->set(0, 0.6);
  const auto second_goal_x = pose.size() + 3;
  scene.goal_poses_3d->set(second_goal_x, nan);
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.goal_poses_3d->set(second_goal_x, 1);
  mask[second_goal_x] = 1;
  scene.goal_poses_3d->set_mask(std::move(mask));
  rejects<std::invalid_argument>([&] { scene.validate(); });
}
void position_covariances_are_symmetric_and_rotate_with_the_scene() {
  auto scene = make_scene();
  // Known to 0.3 m along x and 0.2 m along y, with x and y correlated.
  const std::vector<double> covariance{0.09, 0.02, 0, 0.02, 0.04,
                                       0,    0,    0, 0.25};
  std::vector<double> values;
  for (int row = 0; row < 3; ++row)
    values.insert(values.end(), covariance.begin(), covariance.end());
  scene.ego->position_covariances_3d =
      Array<double>::from_values(values, {3, 3, 3});
  std::vector<uint8_t> mask(27, 0);
  std::fill_n(mask.begin() + 18, 9, 1);
  scene.ego->position_covariances_3d->set_mask(mask);
  scene.validate();
  {
    const auto current =
        scene.current_frame().ego_status->position_covariance_3d;
    check(current && current->at(0) == 0.09 && current->at(1) == 0.02,
          "frame retains its position covariance");
  }
  check(!scene.frame_at(2).ego_status->position_covariance_3d,
        "fully masked covariance is unavailable");
  check(scene.slice_time(1, 3).ego->position_covariances_3d->shape() ==
            std::vector<uint64_t>{2, 3, 3},
        "a slice keeps the covariance rows of its interval");

  // A quarter turn of the Scene swaps the x and y variances and flips the sign
  // of their correlation; the vertical variance is unchanged.
  const auto turned = scene.reanchor(Pose2D{5, -3, std::acos(-1.) / 2})
                          .ego->position_covariances_3d;
  auto close = [](double a, double b) { return std::abs(a - b) < 1e-15; };
  check(close(turned->at(0), 0.04) && close(turned->at(4), 0.09) &&
            close(turned->at(1), -0.02) && close(turned->at(3), -0.02) &&
            close(turned->at(8), 0.25),
        "a covariance rotates as R C R^T");
  check(!turned->masked(0) && turned->masked(18) && turned->masked(26),
        "a missing covariance stays missing under a new anchor");

  auto invalid = [&](std::size_t index, double value) {
    auto edited = scene;
    edited.ego->position_covariances_3d =
        scene.ego->position_covariances_3d->clone();
    edited.ego->position_covariances_3d->set(index, value);
    rejects<std::invalid_argument>([&] { edited.validate(); });
  };
  invalid(1, 0.5);   // not symmetric
  invalid(4, -0.04); // negative variance
  invalid(0, std::numeric_limits<double>::quiet_NaN());
  {
    auto edited = scene;
    auto partial = mask;
    partial[8] = 1;
    edited.ego->position_covariances_3d =
        scene.ego->position_covariances_3d->clone();
    edited.ego->position_covariances_3d->set_mask(std::move(partial));
    rejects<std::invalid_argument>([&] { edited.validate(); });
  }
  // A correlation larger than the variances allow is not a covariance.
  scene.ego->position_covariances_3d =
      Array<double>::from_values({1, 2, 0, 2, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1,
                                  0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1},
                                 {3, 3, 3});
  rejects<std::invalid_argument>([&] { scene.validate(); });
  // The rule's tolerance is on the smallest eigenvalue, 1e-9 * (1 + trace),
  // as in the Python SDK: -8e-10 passes, -1e-5 beside a unit variance fails.
  auto with_first = [&](std::vector<double> first) {
    first.insert(first.end(),
                 {1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1});
    auto edited = scene;
    edited.ego->position_covariances_3d =
        Array<double>::from_values(std::move(first), {3, 3, 3});
    return edited;
  };
  const double off = -0.5000000004;
  with_first({1, off, off, off, 1, off, off, off, 1}).validate();
  rejects<std::invalid_argument>(
      [&] { with_first({0, 1e-5, 0, 1e-5, 0, 0, 0, 0, 1}).validate(); });
  {
    // Fields added later come last: aggregates written before still compile.
    // Naming every earlier member is complete under
    // -Werror=missing-field-initializers: the new ones have defaults.
    EgoStatus status{{}, {}, {}, {}, 0.25, {}, {}, {}, {}, {}, {}, {}, {}};
    T4Frame frame{7, 0, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    check(status.tire_steering_angle == 0.25 &&
              !status.position_covariance_3d && frame.timestamp_ns == 7 &&
              !frame.start_pose_3d,
          "positional fields keep their meaning");
  }
  // No uncertainty across one axis is still one.
  scene.ego->position_covariances_3d =
      Array<double>::from_values({0.09, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                  0,    0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1},
                                 {3, 3, 3});
  scene.validate();
}

void start_poses_are_rigid_transforms_or_missing() {
  auto scene = make_scene();
  const Transform3D start{0, -1, 0, 4, 1, 0, 0, 2, 0, 0, 1, 0.5, 0, 0, 0, 1};
  std::vector<double> starts(start.begin(), start.end());
  starts.insert(starts.end(), start.begin(), start.end());
  starts.resize(3 * start.size(), 0);
  scene.start_poses_3d =
      Array<double>::from_values(std::move(starts), {3, 4, 4});
  std::vector<uint8_t> mask(scene.start_poses_3d->size(), 1);
  std::fill_n(mask.begin(), 2 * start.size(), 0);
  scene.start_poses_3d->set_mask(mask);
  scene.validate();
  SceneRequirements{{"start"}}.validate(scene);
  {
    const auto current = scene.current_frame().start_pose_3d;
    check(current && current->at(3) == 4 && current->at(7) == 2,
          "frame retains its route start pose");
  }
  check(!scene.frame_at(2).start_pose_3d,
        "fully masked route start is unavailable");
  check(scene.slice_time(1, 3).start_poses_3d->shape() ==
            std::vector<uint64_t>{2, 4, 4},
        "a slice keeps the route start rows of its interval");

  // Seen from an anchor at the start, facing the same way, it is the origin.
  const auto local =
      scene.reanchor(Pose2D{4, 2, std::acos(-1.) / 2}).start_poses_3d;
  auto close = [](double a, double b) { return std::abs(a - b) < 1e-15; };
  check(close(local->at(3), 0) && close(local->at(7), 0) &&
            close(local->at(0), 1) && close(local->at(1), 0) &&
            local->at(11) == 0.5,
        "a route start moves with the Scene anchor and keeps its height");
  check(local->masked(2 * 16), "a missing route start stays missing");

  scene.start_poses_3d->set(0, 0.7);
  rejects<std::invalid_argument>([&] { scene.validate(); });
  scene.start_poses_3d.reset();
  rejects<std::invalid_argument>(
      [&] { SceneRequirements{{"start"}}.validate(scene); });
}

void a_plan_is_keyed_to_a_scene_anchor_and_times_its_poses() {
  T4Scene scene;
  scene.scene_metadata.scene_id = "drive/0001";
  scene.timestamps_ns = Array<int64_t>::from_values({1000, 1100, 1200}, {3});
  scene.current_index = 1;
  // Two candidates of two poses: x, y, yaw in the anchor's vehicle axes.
  auto plan = EgoPlan::for_scene(
      scene,
      Array<double>::from_values({1, 0, 0, 2, 0, 0, 1, 0.5, 0.1, 2, 1, 0.2},
                                 {2, 2, 3}),
      100, Array<double>::from_values({0.9, 0.1}, {2}));
  plan.validate();
  check(plan.scene_id == "drive/0001" && plan.timestamp_ns == 1100,
        "plan is keyed to the Scene anchor");
  const auto times = plan.timestamps_ns();
  check(times.shape() == std::vector<uint64_t>{2} && times.at(0) == 1200 &&
            times.at(1) == 1300,
        "the first pose is one interval after the anchor");
  check(plan.is_for(scene), "plan belongs to its Scene");
  auto moved = scene;
  moved.current_index = 2;
  auto other = scene;
  other.scene_metadata.scene_id = "drive/0002";
  check(!plan.is_for(moved) && !plan.is_for(other),
        "another anchor or Scene has no plan");

  EgoPlans plans{
      {plan}, PlanSource{"planner", "1.2", std::nullopt, {"ego", "lidar"}, 25}};
  plans.validate();
  check(plans.find(scene) == &plans.plans[0] && plans.find(other) == nullptr,
        "plans are found by Scene anchor");
  plans.plans.push_back(plan);
  rejects<std::invalid_argument>([&] { plans.validate(); });

  const auto invalid = [&](auto edit) {
    auto changed = plan;
    edit(changed);
    rejects<std::invalid_argument>([&] { changed.validate(); });
  };
  invalid([](EgoPlan &p) { p.scene_id.clear(); });
  invalid([](EgoPlan &p) { p.turn_indicator = 5; });
  plan.turn_indicator = 2;
  plan.validate();
  invalid([](EgoPlan &p) { p.interval_ns = 0; });
  invalid([](EgoPlan &p) {
    p.timestamp_ns = std::numeric_limits<int64_t>::max() - 150;
  });
  invalid([](EgoPlan &p) { p.poses = Array<double>({2, 2, 2}); });
  invalid([](EgoPlan &p) { p.poses = Array<double>({0, 2, 3}); });
  invalid([](EgoPlan &p) { p.poses = Array<double>({2, 0, 3}); });
  invalid([](EgoPlan &p) {
    p.poses = p.poses.clone();
    p.poses.set(0, std::numeric_limits<double>::quiet_NaN());
  });
  invalid([](EgoPlan &p) {
    p.poses = p.poses.clone();
    p.poses.set_mask(std::vector<uint8_t>(12, 1));
  });
  invalid([](EgoPlan &p) { p.scores = Array<double>({3}); });
  invalid([](EgoPlan &p) {
    p.scores = Array<double>::from_values(
        {1, std::numeric_limits<double>::infinity()}, {2});
  });
  invalid([](EgoPlan &p) { p.scene_sha256 = std::string(64, 'A'); });
  invalid([](EgoPlan &p) { p.scene_sha256 = std::string(63, 'a'); });
  plan.scene_sha256 = std::string(64, 'a');
  plan.validate();

  const auto invalid_source = [&](auto edit) {
    EgoPlans changed{{plan}, PlanSource{"planner"}};
    edit(*changed.source);
    rejects<std::invalid_argument>([&] { changed.validate(); });
  };
  invalid_source([](PlanSource &s) { s.name.clear(); });
  invalid_source([](PlanSource &s) { s.revision = ""; });
  invalid_source([](PlanSource &s) { s.training_data = ""; });
  invalid_source([](PlanSource &s) { s.inputs = {"radar"}; });
  invalid_source([](PlanSource &s) { s.inputs = {"map", "map"}; });
  PlanSource every{"planner"};
  every.inputs = plan_inputs();
  every.validate();
}

void object_probabilities_are_ranged_and_sliced_with_their_objects() {
  BoxAnnotations boxes;
  boxes.positions = Array<double>({3, 3});
  boxes.label_probabilities = Array<double>::from_values({0.9, 0.4, 1.0}, {3});
  boxes.label_probabilities->set_mask(std::vector<uint8_t>{0, 1, 0});
  boxes.existence_probabilities =
      Array<double>::from_values({0.7, 0.7, 0.6}, {3});
  scene_detail::check_objects(boxes);
  const auto last = scene_detail::cut_columns(boxes, 2, 1);
  check(last.label_probabilities->at(0) == 1.0 &&
            last.existence_probabilities->at(0) == 0.6,
        "probabilities are sliced with their objects");
  for (double bad : {1.5, -0.1, std::numeric_limits<double>::quiet_NaN()}) {
    auto changed = boxes;
    changed.existence_probabilities =
        Array<double>::from_values({0.7, bad, 0.6}, {3});
    rejects<std::invalid_argument>(
        [&] { scene_detail::check_objects(changed); });
  }
  auto short_column = boxes;
  short_column.label_probabilities = Array<double>({2});
  rejects<std::invalid_argument>(
      [&] { scene_detail::check_objects(short_column); });
}

void scene_provenance_is_checked_and_follows_slices() {
  BoxAnnotations boxes;
  boxes.positions = Array<double>({2, 3});
  boxes.class_names =
      std::vector<std::optional<std::string>>{"vehicle.car", std::nullopt};
  scene_detail::check_objects(boxes);
  const auto second = scene_detail::cut_columns(boxes, 1, 1);
  check(second.class_names && second.class_names->size() == 1 &&
            !second.class_names->at(0),
        "class names are sliced with their objects");
  auto empty_name = boxes;
  empty_name.class_names->at(0) = std::string();
  rejects<std::invalid_argument>(
      [&] { scene_detail::check_objects(empty_name); });
  auto short_names = boxes;
  short_names.class_names->pop_back();
  rejects<std::invalid_argument>(
      [&] { scene_detail::check_objects(short_names); });

  auto scene = make_scene();
  scene.scene_metadata.vehicle_id = "vehicle-7";
  scene.annotations.emplace();
  scene.annotations->available =
      Array<bool>::from_values({true, true, true}, {3});
  scene.annotations->source = AnnotationSource::Online;
  scene.validate();
  const auto sliced = scene.slice_time(0, 2);
  check(sliced.annotations->source == AnnotationSource::Online &&
            sliced.scene_metadata.vehicle_id == std::string("vehicle-7"),
        "the annotation source and vehicle follow a slice");
}

void tag_sets_project_their_intervals_onto_a_scene() {
  T4Scene scene;
  scene.timestamps_ns = Array<int64_t>::from_values({8, 9, 10, 11, 12}, {5});
  scene.current_index = 2;
  TagSet tags{AnnotationSource::AutoLabel, "0.1", "vehicle-1", {}, "classifier 2.3"};
  tags.intervals.push_back(
      {0, 10, {{"lateral", "follow_lane"}, {"event", "cruising"}}});
  tags.intervals.push_back({10, 18, {{"lateral", "turn_left"}}, 10});
  tags.intervals.push_back({11, 11, {{"event", "stopped"}}});
  tags.intervals.push_back({20, 30, {{"lateral", "follow_lane"}}});
  tags.validate();
  const std::vector<std::string> window{"lateral:follow_lane", "event:cruising",
                                        "lateral:turn_left", "event:stopped"};
  check(tags.scene_tags(scene) == window,
        "a window gets every interval it meets");
  // Half open: the anchor at 10 is in the turn, not the lane before it.
  check(tags.scene_tags(scene, TagScope::Anchor) ==
            std::vector<std::string>{"lateral:turn_left"},
        "the anchor gets the intervals holding it");
  auto invalid = [&](auto edit) {
    auto changed = tags;
    edit(changed);
    rejects<std::invalid_argument>([&] { changed.validate(); });
  };
  invalid([](TagSet &t) { t.intervals[0].end_ns = -1; });
  invalid([](TagSet &t) { t.intervals[1].key_ns = 99; });
  invalid([](TagSet &t) { t.intervals[0].tags.clear(); });
  invalid([](TagSet &t) { t.intervals[0].tags[0].first = "lat:eral"; });
  invalid([](TagSet &t) { t.intervals[0].tags[0].second = " turn"; });
  invalid(
      [](TagSet &t) { t.intervals[0].tags.push_back(t.intervals[0].tags[0]); });
  invalid([](TagSet &t) { t.vehicle_id.clear(); });
  invalid([](TagSet &t) { t.source = AnnotationSource::Unspecified; });
}
} // namespace

int main() {
  try {
    shared_arrays_require_explicit_copy_for_writes();
    scalar_empty_and_external_arrays_preserve_their_meanings();
    consumer_requirements_check_block_and_frame_coverage();
    frames_and_windows_retain_arrays_without_retiming();
    slice_model_data_callback();
    spatial_origin_defaults_to_current_ego();
    validation_distinguishes_invalid_missing_and_empty();
    goals_are_rigid_transforms_or_missing();
    position_covariances_are_symmetric_and_rotate_with_the_scene();
    start_poses_are_rigid_transforms_or_missing();
    a_plan_is_keyed_to_a_scene_anchor_and_times_its_poses();
    object_probabilities_are_ranged_and_sliced_with_their_objects();
    scene_provenance_is_checked_and_follows_slices();
    tag_sets_project_their_intervals_onto_a_scene();
    std::cout
        << "Native data ownership, selection and validation scenarios passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
