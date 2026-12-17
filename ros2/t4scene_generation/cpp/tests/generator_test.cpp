#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <rclcpp/time.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <string_view>
#include <t4_scene/protobuf/scene.hpp>
#include <t4scene_generation/generator.hpp>

namespace fs = std::filesystem;
namespace generation = t4scene::ros2::generation;
using t4scene::SceneMetadata;
using t4scene::T4Scene;
using generation::SceneBuilder;
constexpr int64_t step = 100000000;
void check(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}
nav_msgs::msg::Odometry odom(int64_t time, double x) {
  nav_msgs::msg::Odometry msg;
  msg.header.frame_id = "map";
  msg.child_frame_id = "base_link";
  msg.header.stamp = rclcpp::Time(time);
  msg.pose.pose.position.x = x;
  msg.pose.pose.orientation.z = std::sqrt(0.5);
  msg.pose.pose.orientation.w = std::sqrt(0.5);
  msg.twist.twist.linear.x = 3;
  return msg;
}
autoware_vehicle_msgs::msg::SteeringReport steer(int64_t time, float angle) {
  autoware_vehicle_msgs::msg::SteeringReport msg;
  msg.stamp = rclcpp::Time(time);
  msg.steering_tire_angle = angle;
  return msg;
}

autoware_planning_msgs::msg::LaneletRoute route(int64_t stamp, int64_t lane) {
  autoware_planning_msgs::msg::LaneletRoute msg;
  msg.header.frame_id = "map";
  msg.header.stamp = rclcpp::Time(stamp);
  msg.goal_pose.orientation.w = 1;
  msg.goal_pose.position.x = static_cast<double>(lane);
  auto &segment = msg.segments.emplace_back();
  segment.preferred_primitive.id = lane;
  segment.primitives.push_back(segment.preferred_primitive);
  return msg;
}

void check_route(const SceneBuilder &builder, int64_t cutoff, int64_t lane,
                 int64_t original_stamp) {
  const auto window =
      builder.build_window_with_route(36 * step, {"route"}, cutoff);
  const auto &scene = window.scene;
  const auto &routes = scene.routes.value();
  const auto &current = routes.rows.at(routes.indices.at(scene.current_index));
  check(current.segments.at(0).preferred_lane_id == lane,
        "incorrect active route");
  check(current.timestamp_ns == original_stamp, "route stamp rewritten");
  check(scene.goal_poses_3d->at(scene.current_index * 16 + 3) == lane,
        "route and goal differ");
  check(window.active_route &&
            window.active_route->goal_pose.position.x == lane,
        "source route differs from Scene route");
}

// The position block of the odometry's row-major 6x6 pose covariance.
nav_msgs::msg::Odometry located(int64_t time, double x, double variance_x) {
  auto msg = odom(time, x);
  msg.pose.covariance[0] = variance_x;
  msg.pose.covariance[1] = msg.pose.covariance[6] = 0.02;
  msg.pose.covariance[7] = 0.04;
  msg.pose.covariance[14] = 0.25;
  return msg;
}

void check_position_covariance_and_start_pose(const fs::path &configs) {
  auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
  SceneBuilder builder(configs / "range.yaml");
  autoware_perception_msgs::msg::TrackedObjects tracks;
  tracks.header.frame_id = "map";
  check(builder.convert(tracks, {"frame-0"}).scene_metadata.scene_id == "frame-0",
        "a braced caller-supplied ID must survive single-message conversion");
  const auto without_annotations = builder.convert(tracks, false);
  check(!without_annotations.annotations &&
            !without_annotations.scene_metadata.scene_id.empty(),
        "the single-message annotation switch must still work without an ID");
  check(!builder.convert(odom(0, 0)).ego->position_covariances_3d,
        "an all-zero covariance is not an estimate");
  const auto single = builder.convert(located(0, 0, 0.09));
  check(single.ego->position_covariances_3d &&
            single.ego->position_covariances_3d->at(0) == 0.09 &&
            single.ego->position_covariances_3d->at(4) == 0.04,
        "a converted odometry keeps its position covariance");

  {
    // Close to singular, inside the SDK's tolerance: what the generator takes,
    // the default export must accept, also blended between two messages.
    SceneBuilder edge(configs / "range.yaml");
    auto nearly_singular = [](int64_t time, double x) {
      auto msg = odom(time, x);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          msg.pose.covariance[6 * i + j] = i == j ? 1 : -0.5000000004;
      return msg;
    };
    check(edge.ingest(nearly_singular(0, 0), 0), "odometry rejected");
    check(edge.ingest(located(150000000, 1.5, 0.18), 150000000),
          "odometry rejected");
    check(edge.ingest(nearly_singular(300000000, 3), 300000000),
          "odometry rejected");
    check(edge.ingest(route(0, 7), 0), "route rejected");
    const auto exported = edge.build_range({"covariance-edge"});
    exported.validate();
    check(!exported.ego->position_covariances_3d->masked(0),
          "a covariance within the tolerance is kept");
    // Not positive semidefinite by 1e-5: no covariance, and still a pose.
    auto indefinite = odom(0, 0);
    indefinite.pose.covariance[1] = indefinite.pose.covariance[6] = 1e-5;
    indefinite.pose.covariance[14] = 1;
    const auto converted = builder.convert(indefinite);
    check(!converted.ego->position_covariances_3d &&
              !converted.ego->poses_3d->masked(3),
          "an indefinite covariance is dropped and its pose kept");
  }
  {
    SceneBuilder invalid(configs / "range.yaml");
    auto msg = odom(0, 4);
    msg.pose.covariance[0] = -0.5;
    msg.pose.covariance[7] = 0.04;
    msg.pose.covariance[14] = 1e6;
    check(invalid.ingest(msg, 0), "odometry rejected");
    const auto range = invalid.build_range({"negative-variance"});
    check(!range.ego->position_covariances_3d &&
              range.ego->poses_3d->get(3) == 4,
          "a large Z variance cannot make a negative X variance usable");
  }

  // Rows at 0, 100, 200 and 300 ms from samples at 0, 150 and 300 ms.
  check(builder.ingest(located(0, 0, 0.09), 0), "odometry rejected");
  check(builder.ingest(located(150000000, 1.5, 0.18), 150000000),
        "odometry rejected");
  auto asymmetric = located(300000000, 3, 0.09);
  asymmetric.pose.covariance[1] = 0.5;
  check(builder.ingest(asymmetric, 300000000),
        "a pose with an unusable covariance is still a pose");
  auto with_start = route(0, 7);
  with_start.start_pose.orientation.w = 1;
  with_start.start_pose.position.x = 4;
  with_start.start_pose.position.y = -2;
  check(builder.ingest(with_start, 0), "route rejected");
  const auto scene = builder.build_range({"covariance"});
  check(scene.size() == 4, "range grid");
  const auto &covariances = scene.ego->position_covariances_3d.value();
  check(covariances.shape() == std::vector<uint64_t>{4, 3, 3},
        "covariance column shape");
  check(covariances.at(0) == 0.09 && covariances.at(1) == 0.02 &&
            covariances.at(3) == 0.02 && covariances.at(4) == 0.04 &&
            covariances.at(8) == 0.25,
        "a row on a sample keeps that sample's covariance");
  // Two thirds of the way from 0.09 to 0.18; equal entries stay equal.
  check(close(*covariances.get(9), 0.15) && close(*covariances.get(13), 0.04),
        "an interpolated row blends the covariances of its two samples");
  for (size_t i = 18; i < 36; ++i)
    check(covariances.masked(i),
          "a row that needs a sample without a covariance has none");
  check(!scene.ego->poses_3d->masked(3 * 16 + 3), "the pose itself is kept");

  const auto &starts = scene.start_poses_3d.value();
  const auto last = (scene.size() - 1) * 16;
  check(starts.at(last + 3) == 4 && starts.at(last + 7) == -2 &&
            starts.at(last) == 1,
        "the route's start pose follows the route");
  for (size_t i = 0; i < scene.size() * 16; ++i)
    check(starts.masked(i) == scene.goal_poses_3d->masked(i),
          "a row has a start pose exactly when it has a route");
  check(scene.frame_at(scene.size() - 1).start_pose_3d->at(3) == 4,
        "a frame carries its route's start pose");

  // A start pose without a valid orientation is unknown, not a reason to drop
  // the route.
  SceneBuilder unset(configs / "range.yaml");
  check(unset.ingest(odom(0, 0), 0) &&
            unset.ingest(odom(100000000, 1), 100000000),
        "odometry rejected");
  auto without_start = route(0, 7);
  without_start.start_pose.orientation.w = 0;
  check(unset.ingest(without_start, 0),
        "a route without a start pose is still a route");
  const auto plain = unset.build_range({"plain"});
  check(plain.routes && plain.goal_poses_3d && !plain.start_poses_3d,
        "no start column without a start pose");
  check(!plain.ego->position_covariances_3d,
        "no covariance column from a source that never reports one");
}

void check_polygon_footprints(const fs::path &configs) {
  autoware_perception_msgs::msg::TrackedObjects msg;
  msg.header.frame_id = "map";
  msg.header.stamp = rclcpp::Time(36 * step);
  auto polygon = [&](std::initializer_list<std::array<float, 3>> points) {
    auto &object = msg.objects.emplace_back();
    object.object_id.uuid[0] = static_cast<uint8_t>(msg.objects.size());
    object.shape.type = object.shape.POLYGON;
    object.shape.dimensions.z = 1;
    auto &pose = object.kinematics.pose_with_covariance.pose;
    pose.position.x = 89000;
    pose.position.y = 42000;
    for (const auto &p : points) {
      auto &vertex = object.shape.footprint.points.emplace_back();
      vertex.x = p[0];
      vertex.y = p[1];
      vertex.z = p[2];
    }
  };
  polygon({{-1, 0, 0}, {-0.3f, 0, 0}, {0.4f, 0, 0}, {1, 0, 0}});
  // A thin clockwise ring with a repeated point and closing vertex.
  polygon({{0, 0, 0}, {0, 1e-6f, 0}, {0, 1e-6f, 0}, {1, 1e-6f, 0},
           {1, 0, 0}, {0, 0, 0}});
  // An interior vertex touches the first edge; the next ring backtracks.
  polygon({{0, 0, 0}, {4, 0, 0}, {4, 4, 0}, {2, 0, 0}, {0, 4, 0}});
  polygon({{0, 0, 0}, {4, 0, 0}, {2, 0, 0}, {4, 2, 0}, {0, 2, 0}});
  // Tilted plane with a touching vertex.
  polygon({{0, 0, 0}, {4, 0, 8}, {4, 4, 8}, {2, 0, 4}, {0, 4, 0}});
  // A nonplanar ring whose first three points are collinear in object XY.
  polygon({{0, 0, 0}, {2, 0, 0}, {2, 0, 2}, {0, 0.125f, 2}});

  auto check_row = [](const T4Scene &scene, size_t row) {
    scene.validate();
    const auto &batch = scene.annotations.value();
    const auto &polygons = batch.values.polygons.value();
    const auto &row_offsets = batch.polygon_offsets.value();
    const auto &vertex_offsets = polygons.offsets.value();
    const auto first = row_offsets.at(row);
    const std::array<int64_t, 6> expected{0, 4, 0, 0, 0, 4};
    check(row_offsets.at(row + 1) - first == int64_t(expected.size()),
          "invalid footprints must preserve their tracked objects");
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto object = first + i;
      check(polygons.footprint_available->at(object) == (expected[i] > 0) &&
                vertex_offsets.at(object + 1) - vertex_offsets.at(object) == expected[i],
            "wrong polygon availability or vertex count");
    }
  };

  SceneBuilder window(configs / "window.yaml");
  for (int degrees = 0; degrees < 360; ++degrees) {
    const double half_yaw = degrees * std::acos(-1.0) / 360;
    for (auto &object : msg.objects) {
      auto &orientation = object.kinematics.pose_with_covariance.pose.orientation;
      const double half_roll = (&object == &msg.objects.back()) ? 0.4 : 0.0;
      orientation.x = std::cos(half_yaw) * std::sin(half_roll);
      orientation.y = std::sin(half_yaw) * std::sin(half_roll);
      orientation.z = std::sin(half_yaw) * std::cos(half_roll);
      orientation.w = std::cos(half_yaw) * std::cos(half_roll);
    }
    check_row(window.convert(msg), 0);
  }
  check(window.ingest(odom(36 * step, 36), 36 * step), "odometry rejected");
  check(window.ingest(msg, 36 * step), "polygon objects rejected");
  const auto scene = window.build_latest_window({"polygons"});
  check_row(scene, scene.current_index);

  SceneBuilder offline(configs / "range.yaml");
  check(offline.ingest(odom(36 * step, 36), 36 * step), "odometry rejected");
  check(offline.ingest(msg, 36 * step), "polygon objects rejected");
  check_row(offline.build_range({"polygons"}), 0);

  SceneBuilder online(configs / "online.yaml");
  check(online.ingest(odom(36 * step, 36), 36 * step), "odometry rejected");
  check(online.ingest(msg, 36 * step), "polygon objects rejected");
  const auto online_scene = online.build_latest_window({"polygons"});
  check_row(online_scene, online_scene.current_index);

  // This ring is nearly coplanar. Its small notch survives in Scene XY.
  msg.objects.clear();
  polygon({{0, 0, 0}, {4, 0, 4}, {12, 2, -4}, {2, 1e-20f, 2}, {8, 2, -8}});
  auto &pose = msg.objects.front().kinematics.pose_with_covariance.pose;
  pose.position.x = pose.position.y = 0;
  pose.orientation.x = pose.orientation.y = pose.orientation.z = -0.5;
  pose.orientation.w = 0.5;
  const auto near_planar = online.convert(msg);
  const auto &ring = near_planar.annotations->values.polygons.value();
  check(ring.footprint_available->at(0) && ring.vertices->shape()[0] == 5,
        "nearly coplanar input must retain its valid projected ring");
}

void check_annotation_reuse(const fs::path &configs) {
  SceneBuilder builder(configs / "window.yaml");
  const auto time = 36 * step;
  check(builder.ingest(odom(time, 0), time), "odometry rejected");
  check(builder.ingest(odom(time + step, 0), time + step), "odometry rejected");
  autoware_perception_msgs::msg::TrackedObjects msg;
  msg.header.frame_id = "map";
  msg.header.stamp = rclcpp::Time(time);
  auto &object = msg.objects.emplace_back();
  object.shape.type = object.shape.BOUNDING_BOX;
  auto &pose = object.kinematics.pose_with_covariance.pose;
  pose.orientation.w = 1;
  pose.position.x = 1;
  check(builder.ingest(msg, time), "objects rejected");
  pose.position.x = 2;
  check(builder.ingest(msg, time + 1), "object correction rejected");

  const auto earlier = builder.build_window(time, {"earlier"}, time);
  auto later = builder.build_window(time + step, {"later"}, time + step);
  const auto current_object = [](const T4Scene &scene) {
    return 3 * scene.annotations->box_offsets->at(scene.current_index);
  };
  check(earlier.annotations->values.boxes->positions->at(
            current_object(earlier)) == 1,
        "a correction after the receipt cutoff must be invisible");
  auto &positions = *later.annotations->values.boxes->positions;
  check(positions.at(current_object(later)) == 2,
        "the newer receipt must supply the corrected object");
  positions.set(current_object(later), 3);
  const auto rebuilt = builder.build_window(time + step, {"rebuilt"});
  check(rebuilt.annotations->values.boxes->positions->at(
            current_object(rebuilt)) == 2,
        "editing a returned Scene must leave buffered observations intact");
  builder.discard_before(time + step);
  const auto pruned = builder.build_latest_window({"pruned"});
  check(!pruned.annotations->available.at(pruned.current_index),
        "discarded object observations must be unavailable");
}

void check_duplicate_track_ids(const fs::path &configs) {
  using autoware_perception_msgs::msg::TrackedObject;
  using autoware_perception_msgs::msg::TrackedObjects;
  const auto object = [](uint8_t id, double x, double y = 0, double z = 0) {
    TrackedObject out;
    out.object_id.uuid[0] = id;
    auto &pose = out.kinematics.pose_with_covariance.pose;
    pose.orientation.w = 1;
    pose.position.x = x;
    pose.position.y = y;
    pose.position.z = z;
    return out;
  };
  auto message = [](int64_t stamp, std::initializer_list<TrackedObject> rows) {
    TrackedObjects msg;
    msg.header.frame_id = "map";
    msg.header.stamp = rclcpp::Time(stamp);
    msg.objects = rows;
    return msg;
  };
  // Exercise the same input policy used live and when reading a bag.
  for (const auto *profile : {"online.yaml", "window.yaml"}) {
    SceneBuilder builder(configs / profile);
    const auto time = 36 * step;
    const auto current_positions = [&](int64_t stamp, int64_t received) {
      const auto scene = builder.build_window(stamp, {"objects"}, received);
      const auto &batch = scene.annotations.value();
      const auto row = scene.current_index;
      check(batch.available.at(row) && batch.timestamps_ns->at(row) == stamp,
            "accepted annotation message must keep its timestamp");
      const auto &positions = *batch.values.boxes->positions;
      std::vector<double> x;
      for (auto i = batch.box_offsets->at(row);
           i < batch.box_offsets->at(row + 1); ++i)
        x.push_back(positions.at(3 * i));
      return x;
    };
    check(builder.ingest(odom(time, 0), time), "odometry rejected");
    const auto initial =
        message(time, {object(1, 5), object(1, 5), object(2, 10), object(2, 11),
                       object(3, 20)});
    check(builder.ingest(initial, time), "initial collision rejected");
    check(current_positions(time, time) == std::vector<double>{5, 20},
          "equal rows should collapse and unresolved IDs should be omitted");

    const auto next = time + step;
    check(builder.ingest(odom(next, 0), next), "odometry rejected");
    if (std::string_view(profile) == "window.yaml") {
      check(builder.ingest(message(time, {object(1, 100)}), next + 1),
            "late annotation correction rejected");
      check(builder.ingest(message(next + step, {object(1, 100)}), next - 1),
            "annotation with a later measurement stamp rejected");
    }
    const auto conflict = message(next, {object(1, 100), object(1, 5, 8),
                                         object(1, 6, 0, 100), object(3, 21)});
    check(builder.ingest(conflict, next), "nearest annotation rejected");
    check(current_positions(next, next) == std::vector<double>{6, 21},
          "choose by XY distance using only earlier, already received data");

    const auto last = next + step * 2;
    check(builder.ingest(odom(last, 0), last), "odometry rejected");
    check(builder.ingest(
              message(last, {object(1, 5), object(1, 7), object(3, 22)}), last),
          "tied annotation rejected the whole message");
    const auto expected = std::string_view(profile) == "online.yaml"
                              ? std::vector<double>{22}
                              : std::vector<double>{7, 22};
    check(current_positions(last, last) == expected,
          "resolve against the newest eligible reference or omit a tie");
  }
}

void check_duplicate_track_references(const fs::path &configs) {
  using autoware_perception_msgs::msg::ObjectClassification;
  using autoware_perception_msgs::msg::TrackedObject;
  using autoware_perception_msgs::msg::TrackedObjects;
  SceneBuilder builder(configs / "window.yaml",
                       {{ObjectClassification::TRUCK, {0.4, 0.38}}});
  const auto object = [](uint8_t id, double x) {
    TrackedObject result;
    result.object_id.uuid[0] = id;
    result.kinematics.pose_with_covariance.pose.position.x = x;
    result.kinematics.pose_with_covariance.pose.orientation.w = 1;
    result.kinematics.orientation_availability = result.kinematics.AVAILABLE;
    return result;
  };
  const auto ingest_at = [&](int64_t stamp, int64_t receipt,
                             std::initializer_list<TrackedObject> tracks) {
    TrackedObjects msg;
    msg.header.frame_id = "map";
    msg.header.stamp = rclcpp::Time(stamp);
    msg.objects = tracks;
    check(builder.ingest(msg, receipt), "tracked snapshot rejected");
  };
  const auto current_positions = [&](int64_t stamp) {
    check(builder.ingest(odom(stamp, 0), stamp), "odometry rejected");
    const auto scene = builder.build_recorded_window(stamp, {"references"});
    const auto &batch = scene.annotations.value();
    const auto row = scene.current_index;
    std::vector<double> x;
    for (auto i = batch.box_offsets->at(row);
         i < batch.box_offsets->at(row + 1); ++i)
      x.push_back(batch.values.boxes->positions->at(3 * i));
    return x;
  };
  const int64_t time = 36 * step;
  auto nan_copy = object(1, 12);
  nan_copy.kinematics.twist_with_covariance.twist.linear.x =
      std::numeric_limits<double>::quiet_NaN();
  auto long_copy = nan_copy;
  long_copy.object_id.uuid[0] = 5;
  long_copy.shape.footprint.points.resize(256);
  auto previous = object(2, 0);
  previous.classification.emplace_back().label = ObjectClassification::TRUCK;
  previous.classification.front().probability = 1;
  ingest_at(time, time,
            {nan_copy, nan_copy, previous, object(3, 20), long_copy, long_copy});
  const auto initial = current_positions(time);
  check(initial.size() == 4 && initial.front() == 12 && initial.back() == 12,
        "identical masked entries should collapse even when serialization grows");
  // The same-stamp correction removes ID 3 and keeps ID 2.
  ingest_at(time, time + 1, {previous});

  auto near = previous;
  auto far = previous;
  near.kinematics.pose_with_covariance.pose.position.x = 0.05;
  far.kinematics.pose_with_covariance.pose.position.x = 0.18;
  const auto next = time + step;
  ingest_at(next, next, {far, near, object(3, 20.1), object(3, 23)});
  const auto resolved = current_positions(next);
  check(resolved.size() == 1 && std::abs(resolved[0] - 0.24) < 1e-12,
        "link by raw XY and ignore superseded snapshots");

  const auto stale = next + 11 * step;
  ingest_at(stale, stale, {far, near, object(4, 30)});
  check(current_positions(stale) == std::vector<double>{30},
        "a stale observation must not resolve a conflicting ID");
}

void check_window_retention(const fs::path &configs, const fs::path &work) {
  check(SceneBuilder(configs / "online.yaml").window_retention_ns() == 46 * step,
        "online retention must include the 1 s tracked-object lookback");

  SceneBuilder recorded(configs / "window.yaml");
  check(recorded.ingest(odom(37 * step, 37), 37 * step + 5),
        "anchor odometry rejected");
  check(recorded.ingest(odom(37 * step, 37.5), 37 * step + 7),
        "duplicate odometry rejected in sorted profile");
  check(recorded.ingest(odom(37 * step, 37.25), 37 * step + 6),
        "out-of-order receipt rejected in sorted profile");
  check(recorded.ingest(odom(36 * step, 36), 36 * step),
        "out-of-order odometry rejected in sorted profile");
  check(recorded.ingest(steer(36 * step, 0.25), 37 * step + 7),
        "visible steer rejected");
  check(recorded.ingest(steer(37 * step, 0.5), 37 * step + 8),
        "late steer rejected");
  check(recorded.ingest(odom(38 * step, 38), 38 * step + 5),
        "future odometry rejected");
  check(recorded.ingest(odom(40 * step, 40), 40 * step + 5),
        "later future odometry rejected");
  check(recorded.observation_timestamps_ns("odometry") ==
            std::vector<int64_t>{36 * step, 37 * step, 38 * step, 40 * step},
        "wrong odometry observation timestamps");
  check(recorded.odometry_positions() ==
            std::vector<std::array<double, 3>>{
                {36, 0, 0}, {37.5, 0, 0}, {38, 0, 0}, {40, 0, 0}},
        "positions must match sorted unique timestamps and receipts");
  const auto cutoff = 37 * step + 8;
  check(recorded.ingest(route(34 * step, 11), cutoff - 1), "route rejected");
  check(recorded.ingest(route(35 * step, 22), cutoff), "route rejected");
  check(recorded.ingest(route(36 * step, 33), 38 * step + 5),
        "future route rejected");
  const auto default_window =
      recorded.build_recorded_window_with_route(37 * step, {"recorded"});
  const auto &replay = default_window.scene;
  check(replay.ego->tire_steering_angles->at(replay.current_index) == 0.25,
        "late steer leaked into a recorded decision");
  check(replay.ego->poses_3d->at(16 * (replay.current_index + 1) + 3) == 38,
        "future odometry must remain visible to recorded target rows");
  check(default_window.active_route &&
            default_window.active_route->goal_pose.position.x == 11,
        "default recorded cutoff must select the route at odometry receipt");
  const auto explicit_window =
      recorded.build_recorded_window_with_route(37 * step, {"recorded-tick"},
                                                cutoff);
  const auto &explicit_replay = explicit_window.scene;
  check(explicit_replay.ego->tire_steering_angles->at(
            explicit_replay.current_index) == 0.5,
        "an explicit cutoff must include what the decision received");
  check(explicit_replay.ego->odometry_timestamps_ns->get(
            explicit_replay.current_index + 3) == 40 * step,
        "the input cutoff must not hide recorded future odometry");
  check(explicit_window.active_route &&
            rclcpp::Time(explicit_window.active_route->header.stamp)
                    .nanoseconds() == 35 * step &&
            explicit_window.active_route->goal_pose.position.x == 22 &&
            explicit_replay.goal_poses_3d->at(
                explicit_replay.current_index * 16 + 3) == 22,
        "the source route must match the recorded current row");
  check(explicit_replay.goal_poses_3d->at(
            (explicit_replay.current_index + 3) * 16 + 3) == 33,
        "a future route must not replace the source route at the cutoff");
  const auto bounded = recorded.build_window(37 * step, {"bounded"}, cutoff);
  check(!bounded.ego->odometry_timestamps_ns->get(bounded.current_index + 3),
        "build_window must still apply its cutoff to future rows");

  const auto path = work / "retention.yaml";
  std::ofstream(path) << R"(mode: window
grid: {interval_ns: 100000000, history_steps: 2, future_steps: 5}
frames: {scene: map, body: base_link}
inputs: {odometry: /odometry, acceleration: /acceleration}
observations: {visibility: decision_snapshot, timestamp_order: sorted}
resampling:
  odometry: {method: interpolate, max_interpolation_gap_ns: 300000000}
  acceleration: {method: previous, max_age_ns: 400000000, options: {axes: body}}
)";
  check(SceneBuilder(path).window_retention_ns() == 9 * step,
        "retention needs odometry support for body acceleration at the history edge");
}

void check_recorded_acceleration_endpoints(const fs::path &work) {
  const auto config = work / "acceleration.yaml";
  std::ofstream(config) << R"(mode: window
grid: {interval_ns: 100000000, history_steps: 0, future_steps: 0}
frames: {scene: map, body: base_link}
inputs: {odometry: /odom, acceleration: /accel}
observations: {visibility: all_observations, timestamp_order: sorted}
resampling:
  odometry: {method: interpolate, max_delta_ns: 0}
  acceleration:
    method: interpolate
)";
  const auto bag = work / "acceleration_bag";
  {
    rosbag2_cpp::Writer writer;
    writer.open(bag.string());
    const auto write = [&](int stamp, int receipt, const char *frame, double x) {
      geometry_msgs::msg::AccelWithCovarianceStamped msg;
      msg.header.frame_id = frame;
      msg.header.stamp = rclcpp::Time(stamp * step);
      msg.accel.accel.linear.x = x;
      writer.write(msg, "/accel", rclcpp::Time(receipt * step));
    };
    write(2, 2, "map", 2);
    write(4, 4, "map", 40);
    writer.write(odom(5 * step, 0), "/odom", rclcpp::Time(5 * step));
    write(6, 6, "map", 60);
    write(8, 8, "map", 8);
    // Each correction needs odometry that is missing at its stamp.
    write(4, 9, "base_link", 400);
    write(6, 9, "base_link", 600);
  }
  const auto replay = generation::open_bag(bag, config);
  const auto x_at_cutoff = [&](int receipt) {
    const auto scene = replay->build_window(5 * step, {"accel"}, receipt * step);
    const auto &accel = *scene.ego->accelerations_3d;
    check(!accel.masked(0), "missing recorded acceleration");
    return accel.at(0);
  };
  check(x_at_cutoff(8) == 50, "use the visible scene-axis endpoints");
  check(x_at_cutoff(9) == 5, "skip unsupported corrections on both sides");

  std::ofstream(config, std::ios::app) << "    options: {axes: body}\n";
  const auto body = generation::open_bag(bag, config);
  const auto earliest = std::numeric_limits<int64_t>::min();
  check(body->ingest(odom(2 * step, 2), earliest), "early odometry rejected");
  const auto early = body->build_window(2 * step, {"early"}, earliest);
  check(!early.ego->odometry_timestamps_ns->masked(0) &&
            early.ego->odometry_timestamps_ns->at(0) == 2 * step,
        "receipt cutoff must include measurements ahead of the receipt clock");
  check(body->ingest(odom(8 * step, 8), 12 * step), "late odometry rejected");
  const auto before = body->build_window(5 * step, {"before"}, 11 * step);
  check(before.ego->accelerations_3d->masked(0),
        "late rotation leaked into replay");
  const auto after = body->build_window(5 * step, {"after"}, 12 * step);
  const auto &accel = *after.ego->accelerations_3d;
  check(!accel.masked(1) && std::abs(accel.at(1) - 5) < 1e-9,
        "retain usable body acceleration at both odometry gap boundaries");
  body->discard_before(3 * step);
  check(body->build_window(5 * step, {"pruned"}, 12 * step)
            .ego->accelerations_3d->masked(0),
        "discarded endpoint must disappear from the indexed window");
}

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      return 2;
    fs::path configs = argv[1];
    auto pattern = (fs::path(argv[2]) / "generation-test-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
      throw std::runtime_error("cannot create test directory");
    fs::path work = pattern, bag = work / "test_bag";
    check_recorded_acceleration_endpoints(work);
    check_polygon_footprints(configs);
    check_position_covariance_and_start_pose(configs);
    check_annotation_reuse(configs);
    check_duplicate_track_ids(configs);
    check_duplicate_track_references(configs);
    check_window_retention(configs, work);
    SceneBuilder live(configs / "online.yaml");
    {
      rosbag2_cpp::Writer writer;
      writer.open(bag.string());
      for (int i = 0; i <= 36; ++i) {
        auto msg = odom(i * step, i);
        writer.write(msg, live.topic("odometry"), rclcpp::Time(i * step));
        live.ingest(msg, i * step);
      }
      // Both steering samples arrive after the anchor. The live snapshot has
      // already received both and rejects the second one's older stamp.
      auto first = steer(36 * step, 0.25);
      auto late = steer(35 * step, 0.5);
      writer.write(first, live.topic("steering"), rclcpp::Time(36 * step + 1));
      writer.write(late, live.topic("steering"), rclcpp::Time(36 * step + 2));
      check(live.ingest(first, 36 * step + 1), "first arrival rejected");
      check(!live.ingest(late, 36 * step + 2), "out-of-order arrival accepted");
      const auto main = route(20 * step, 101);
      const auto temporary = route(30 * step, 202);
      auto record_route = [&](const auto &msg, int64_t received) {
        writer.write(msg, live.topic("route"), rclcpp::Time(received));
        check(live.ingest(msg, received), "route arrival rejected");
      };
      record_route(main, 36 * step - 1);
      record_route(temporary, 36 * step + 3);
      record_route(main, 36 * step + 4);
    }
    auto window = live.build_latest_window({"window"});
    check(window.size() == 37 && window.current_index == 36, "window grid");
    check(std::abs(window.ego->velocities_3d->at(1) - 3) < 1e-9,
          "child-frame velocity rotation");
    check(window.ego->tire_steering_angles->masked(35) &&
              window.ego->tire_steering_timestamps_ns->masked(35) &&
              !window.ego->tire_steering_angles->masked(36) &&
              window.ego->tire_steering_angles->at(36) == 0.25,
          "rows before the first admitted steering measurement must be missing");
    SceneMetadata invalid_metadata{"sample"};
    invalid_metadata.tags = {"missing-separator"};
    const auto rejects_invalid_metadata = [](auto &&operation) {
      try {
        operation();
      } catch (const std::invalid_argument &error) {
        return std::string_view(error.what()) == "expected key:value tag";
      }
      return false;
    };
    const auto unchecked = live.build_latest_window(invalid_metadata);
    check(rejects_invalid_metadata([&] { unchecked.validate(); }),
          "online scene must still be checked by explicit validation");
    const auto replay =
        generation::open_bag(bag, configs / "online.yaml");
    const auto shifted =
        generation::open_bag(bag, configs / "online.yaml", {}, -step);
    const auto anchor = 37 * step;
    const auto before =
        shifted->build_window_with_route(anchor, {"before"}, anchor);
    const auto after =
        shifted->build_window_with_route(anchor, {"after"}, anchor + 3);
    check(before.scene.ego->tire_steering_angles->masked(36) &&
              after.scene.ego->tire_steering_timestamps_ns->at(36) == anchor,
          "steering measurement and receipt must both use the Scene clock");
    check(before.active_route && after.active_route &&
              before.active_route->goal_pose.position.x == 101 &&
              after.active_route->goal_pose.position.x == 202 &&
              rclcpp::Time(after.active_route->header.stamp).nanoseconds() ==
                  31 * step,
          "shifted route selection and header stamp");
    for (const auto *builder : {&live, replay.get()}) {
      check_route(*builder, 36 * step, 101, 20 * step);
      check_route(*builder, 36 * step + 3, 202, 30 * step);
      check_route(*builder, 36 * step + 4, 101, 20 * step);
    }
    check(replay->ingest(route(25 * step, 303), 36 * step + 4),
          "route sharing the receipt timestamp rejected");
    check_route(*replay, 36 * step + 4, 303, 25 * step);
    check(t4scene::protobuf::to_proto(replay->build_window(36 * step, {"window"}))
                  .SerializeAsString() ==
              t4scene::protobuf::to_proto(window).SerializeAsString(),
          "bag/live parity");
    check(replay->build_window(36 * step, {"decision"}, 36 * step)
              .ego->tire_steering_angles->masked(36),
          "decision replay included a late message");
    replay->discard_before(36 * step + 5);
    check_route(*replay, 36 * step + 5, 303, 25 * step);
    {
      std::ifstream input(configs / "online.yaml");
      std::string cfg((std::istreambuf_iterator<char>(input)), {});
      cfg.replace(cfg.find("decision_snapshot"),
                  std::string("decision_snapshot").size(), "at_anchor");
      constexpr std::string_view skip_validation = "validate_scene: false";
      cfg.replace(cfg.find(skip_validation), skip_validation.size(),
                  "validate_scene: true");
      std::ofstream(work / "strict.yaml") << cfg;
      auto strict = generation::open_bag(bag, work / "strict.yaml");
      check(strict->build_latest_window({"strict"})
                .ego->tire_steering_angles->masked(36),
            "late message leaked into at_anchor");
      check(rejects_invalid_metadata(
                [&] { strict->build_latest_window(invalid_metadata); }),
            "enabled validation must reject invalid scene metadata");
    }
    auto offline =
        generation::open_bag(bag, configs / "range.yaml");
    check(rejects_invalid_metadata(
              [&] { offline->build_range(invalid_metadata); }),
          "validation must be enabled when the setting is absent");
    auto range = offline->build_range({"range"}, 34 * step + 1, 36 * step + 1);
    check(range.current_index == 0 && range.size() == 2 &&
              range.timestamps_ns.at(0) == 35 * step,
          "range bounds");
    check(range.ego->tire_steering_angles->at(0) == 0.5, "offline reordering");
    check(offline->build_range({"bag"}).size() == 37, "complete recording");
    offline->ingest(steer(35 * step, 0.75), 37 * step);
    check(offline->build_range({"bag"}).ego->tire_steering_angles->at(35) ==
              0.75,
          "duplicate measurement");
    SceneBuilder sparse(configs / "range.yaml");
    sparse.ingest(odom(0, 0), 0);
    sparse.ingest(odom(2 * step, 2), 2 * step);
    sparse.ingest(odom(6 * step, 6), 6 * step);
    sparse.ingest(steer(0, 0.25), 0);
    sparse.ingest(steer(2 * step, 0.5), 2 * step);
    auto sampled = sparse.build_range({"sparse"});
    check(sampled.ego->poses_3d->at(16 + 3) == 1 &&
              sampled.ego->odometry_timestamps_ns->at(1) == step,
          "interpolated translation or timestamp");
    check(sampled.ego->tire_steering_angles->at(1) == 0.375 &&
              sampled.ego->tire_steering_timestamps_ns->at(1) == step,
          "interpolated steering angle or timestamp");
    check(!sampled.ego->poses_3d->masked(4 * 16) &&
              sampled.ego->poses_3d->at(4 * 16 + 3) == 4 &&
              sampled.ego->odometry_timestamps_ns->at(4) == 4 * step,
          "odometry must interpolate when both samples are 200 ms away");
    check(!sampled.ego->tire_steering_angles->masked(4) &&
              sampled.ego->tire_steering_angles->at(4) == 0.5 &&
              sampled.ego->tire_steering_timestamps_ns->at(4) == 2 * step,
          "steering hold at 200 ms must retain the measurement time");
    check(sampled.ego->odometry_timestamps_ns->masked(5) &&
              sampled.ego->tire_steering_timestamps_ns->masked(5) &&
              !sampled.ego->available->at(5),
          "observations beyond the per-side limit must remain missing");
    auto held = live.build_window(37 * step, {"held"});
    check(held.ego->odometry_timestamps_ns->at(36) == 36 * step &&
              held.ego->tire_steering_angles->at(36) == 0.25,
          "hold must preserve its source time");
    live.discard_before(37 * step);
    check(!live.ingest(odom(36 * step, 36), 38 * step),
          "pruned sample readmitted");
    live.reset();
    check(window.ego->tire_steering_angles->at(36) == 0.25,
          "snapshot ownership");
    bool rejected = false;
    try {
      live.build_latest_window({"empty"});
    } catch (const std::runtime_error &e) {
      rejected = std::string(e.what()).find("no odometry anchor") !=
                 std::string::npos;
    }
    check(rejected, "latest window requires an anchor");
    live.ingest(odom(36 * step, 36), 36 * step);
    auto startup = live.build_latest_window({"startup"});
    check(startup.current_index == 36 &&
              startup.ego->odometry_timestamps_ns->masked(35) &&
              startup.ego->odometry_timestamps_ns->at(36) == 36 * step,
          "startup must retain missing history and the observed anchor");
    fs::remove_all(work);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
