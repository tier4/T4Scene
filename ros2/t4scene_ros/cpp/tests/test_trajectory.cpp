#include <t4scene_ros/trajectory.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

using t4scene::Array;
using t4scene::PlanningOutput;
using t4scene::ros2::from_trajectory;
using t4scene::ros2::to_trajectory;

namespace {
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

template <typename F> void expect_invalid(F convert, const char *message) {
  try {
    convert();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error(message);
}
} // namespace

int main() {
  const double half_pi = std::acos(-1.0) / 2;
  const std::array<double, 3> anchor{4, 10, half_pi};
  PlanningOutput plan{
      -1, 600'000'000,
      Array<double>::from_values({2, 0, 0, 2, 1, -half_pi}, {1, 2, 3})};
  plan.longitudinal_velocity_mps = Array<double>::from_values({-2, 0}, {1, 2});
  plan.acceleration_mps2 = Array<double>::from_values({1, -2}, {1, 2});
  plan.front_wheel_angle_rad = Array<double>::from_values({0.125, 0}, {1, 2});
  const auto msg =
      to_trajectory(plan, anchor, std::array<double, 3>{-1, -0.5, 0.25});
  check(msg.header.frame_id == "map" && msg.header.stamp.sec == -1 &&
            msg.header.stamp.nanosec == 999'999'999,
        "expected the original plan clock in map axes");
  check(msg.points.size() == 3 && msg.points[0].pose.position.x == 4 &&
            msg.points[0].longitudinal_velocity_mps == -1 &&
            msg.points[0].time_from_start.nanosec == 0,
        "missing initial point");
  check(msg.points[0].acceleration_mps2 == 0.5 &&
            msg.points[1].acceleration_mps2 == -1 &&
            msg.points[2].acceleration_mps2 == -2,
        "ROS trajectory acceleration follows absolute speed in reverse");
  const auto &last = msg.points[2];
  check(std::abs(last.pose.position.x - 3) < 1e-10 &&
            last.pose.position.y == 12 && last.pose.orientation.w == 1 &&
            last.time_from_start.sec == 1 &&
            last.time_from_start.nanosec == 200'000'000,
        "expected the second future pose after 1.2 seconds");

  const auto restored = from_trajectory(msg, anchor);
  check(restored.timestamp_ns == -1 && restored.interval_ns == 600'000'000 &&
            restored.poses.shape() == plan.poses.shape(),
        "the initial point must not shift the plan grid");
  for (std::size_t i = 0; i < plan.poses.size(); ++i)
    check(std::abs(restored.poses.at(i) - plan.poses.at(i)) < 1e-10,
          "expected the original vehicle axes");
  check(restored.longitudinal_velocity_mps.value().at(0) == -2 &&
            restored.longitudinal_velocity_mps.value().at(1) == 0 &&
            restored.acceleration_mps2.value().at(0) == 1 &&
            restored.acceleration_mps2.value().at(1) == -2 &&
            restored.front_wheel_angle_rad.value().at(0) == 0.125 &&
            restored.front_wheel_angle_rad.value().at(1) == 0,
        "motion must retain signs and explicit zeros");

  auto invalid = msg;
  auto reject = [&](const char *why) {
    expect_invalid([&] { from_trajectory(invalid, anchor); }, why);
    invalid = msg;
  };
  invalid.header.frame_id = "base_link";
  reject("accepted a non-map trajectory");
  invalid.header.stamp.nanosec = 1'000'000'000;
  reject("accepted a malformed header stamp");
  invalid.points.clear();
  reject("accepted an empty trajectory");
  invalid.points.resize(1);
  reject("accepted only an initial point");
  invalid.points[0].pose.position.x += 0.01;
  reject("discarded an initial point away from the anchor");
  invalid.points[0].pose.orientation.z *= -1;
  reject("discarded an initial point with a different heading");
  invalid.points[1].pose.orientation.z = 0;
  invalid.points[1].pose.orientation.w = 0;
  reject("accepted a zero quaternion");
  invalid.points[2].pose.orientation.x = std::sqrt(0.5);
  invalid.points[2].pose.orientation.w = std::sqrt(0.5);
  reject("accepted a roll rotation");
  invalid.points[1].time_from_start.sec = -1;
  reject("accepted a negative duration");
  ++invalid.points.back().time_from_start.nanosec;
  reject("accepted a trajectory with a one-nanosecond grid error");
  invalid.points.back().time_from_start.nanosec = 1'000'000'000;
  reject("accepted an invalid nanosecond component");
  invalid.points[1].time_from_start.nanosec = 0;
  reject("accepted two initial points");
  invalid.points[1].acceleration_mps2 = std::numeric_limits<float>::infinity();
  reject("accepted an infinite acceleration");

  const auto no_initial = to_trajectory(plan, anchor);
  check(no_initial.points.size() == 2 &&
            from_trajectory(no_initial, anchor).interval_ns == 600'000'000,
        "the first future sample must set the grid without an initial point");

  autoware_planning_msgs::msg::Trajectory projected;
  projected.header.frame_id = "map";
  auto &point = projected.points.emplace_back();
  point.pose.position.x = 4'000'000.05;
  point.pose.position.y = 5'000'000.1;
  point.pose.position.z = 30;
  point.pose.orientation.z = -std::sqrt(0.5);
  point.pose.orientation.w = -std::sqrt(0.5);
  point.time_from_start.nanosec = 20;
  const std::array<double, 3> origin{4'000'000, 5'000'000, half_pi};
  const auto local = from_trajectory(projected, origin);
  check(local.interval_ns == 20 && std::abs(local.poses.at(0) - 0.1) < 1e-8 &&
            std::abs(local.poses.at(1) + 0.05) < 1e-8 &&
            std::abs(local.poses.at(2)) < 1e-10,
        "projected coordinates or equivalent quaternion lost precision");
  const auto flat = to_trajectory(local, origin);
  check(std::abs(flat.points[0].pose.position.x - 4'000'000.05) < 1e-8 &&
            flat.points[0].pose.position.z == 0,
        "the planar projection must preserve x and omit height");
  auto bad_origin = origin;
  bad_origin[2] = std::numeric_limits<double>::quiet_NaN();
  expect_invalid([&] { from_trajectory(projected, bad_origin); },
                 "accepted a non-finite anchor");

  plan.interval_ns = 1'073'741'824'000'000'000;
  expect_invalid([&] { to_trajectory(plan, anchor); },
                 "the second point exceeded the ROS Duration range");
  plan.interval_ns = 1;
  plan.timestamp_ns = std::numeric_limits<int64_t>::max() - 1;
  expect_invalid([&] { to_trajectory(plan, anchor); },
                 "accepted an overflowing plan grid");
  plan.timestamp_ns = 0;
  expect_invalid(
      [&] {
        to_trajectory(plan, anchor, std::array<double, 3>{1e100, 0, 0});
      },
      "accepted a speed outside the ROS float32 range");
  plan.acceleration_mps2.reset();
  expect_invalid([&] { to_trajectory(plan, anchor); },
                 "accepted a missing acceleration");
}
