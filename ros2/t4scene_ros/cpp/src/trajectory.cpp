#include <t4scene_ros/trajectory.hpp>

#include "numeric.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <t4scene_ros/frames.hpp>
#include <t4scene_ros/time.hpp>

namespace t4scene::ros2 {
namespace {
using autoware_planning_msgs::msg::Trajectory;
using autoware_planning_msgs::msg::TrajectoryPoint;
constexpr int64_t ns_per_second = 1'000'000'000;
constexpr int64_t max_duration_ns =
    (int64_t{std::numeric_limits<int32_t>::max()} + 1) * ns_per_second - 1;

// PlanningOutput uses forward-positive acceleration. TrajectoryPoint uses
// change in absolute speed. At rest there is no reverse direction to infer.
double convert_acceleration(float velocity, double acceleration) {
  return velocity < 0 ? -acceleration : acceleration;
}

void check_anchor(const std::array<double, 3> &anchor) {
  for (const double value : anchor)
    if (!std::isfinite(value))
      throw std::invalid_argument("missing or non-finite plan anchor");
}

int64_t offset_ns(const TrajectoryPoint &point) {
  const auto &time = point.time_from_start;
  if (time.sec < 0 || time.nanosec >= ns_per_second)
    throw std::invalid_argument("invalid trajectory time_from_start");
  return time.sec * ns_per_second + time.nanosec;
}

double relative_yaw(const geometry_msgs::msg::Quaternion &q, double yaw) {
  if (!(std::abs(q.x) <= 1e-6 && std::abs(q.y) <= 1e-6 &&
        std::abs(std::hypot(q.z, q.w) - 1) <= 1e-3))
    throw std::invalid_argument("expected a planar unit quaternion");
  const double heading = 2 * std::atan2(q.z, q.w) - yaw;
  return std::atan2(std::sin(heading), std::cos(heading));
}
} // namespace

Trajectory
to_trajectory(const PlanningOutput &plan,
              const std::array<double, 3> &world_from_ego,
              const std::optional<std::array<double, 3>> &initial_motion) {
  plan.validate();
  if (plan.poses.shape()[0] != 1 || !plan.longitudinal_velocity_mps ||
      !plan.acceleration_mps2 || !plan.front_wheel_angle_rad)
    throw std::invalid_argument("select one trajectory and supply speed, "
                                "acceleration and front wheel angle");
  check_anchor(world_from_ego);
  const auto [x, y, yaw] = world_from_ego;
  const double c = std::cos(yaw), s = std::sin(yaw);
  Trajectory message;
  message.header.frame_id = "map";
  message.header.stamp = stamp(plan.timestamp_ns);
  const auto count = plan.poses.shape()[1];
  if (count > static_cast<uint64_t>(max_duration_ns / plan.interval_ns))
    throw std::invalid_argument("trajectory time outside ROS Duration range");
  message.points.reserve(count + initial_motion.has_value());
  auto append = [&](int64_t offset, double px, double py, double heading,
                    double speed, double acceleration, double wheel) {
    if (!std::isfinite(px))
      throw std::invalid_argument("missing or non-finite x");
    if (!std::isfinite(py))
      throw std::invalid_argument("missing or non-finite y");
    if (!std::isfinite(heading))
      throw std::invalid_argument("missing or non-finite yaw");
    auto &point = message.points.emplace_back();
    point.time_from_start.sec = static_cast<int32_t>(offset / ns_per_second);
    point.time_from_start.nanosec =
        static_cast<uint32_t>(offset % ns_per_second);
    point.pose.position.x = px;
    point.pose.position.y = py;
    point.pose.orientation.z = std::sin(heading / 2);
    point.pose.orientation.w = std::cos(heading / 2);
    point.longitudinal_velocity_mps = checked_float(speed, "speed");
    point.acceleration_mps2 = checked_float(
        convert_acceleration(point.longitudinal_velocity_mps, acceleration),
        "acceleration");
    point.front_wheel_angle_rad = checked_float(wheel, "front wheel angle");
  };
  if (initial_motion) {
    const auto [speed, acceleration, wheel] = *initial_motion;
    append(0, x, y, yaw, speed, acceleration, wheel);
  }
  for (std::size_t i = 0; i < count; ++i) {
    const double dx = plan.poses.at(3 * i), dy = plan.poses.at(3 * i + 1);
    append(static_cast<int64_t>(i + 1) * plan.interval_ns, x + c * dx - s * dy,
           y + s * dx + c * dy, yaw + plan.poses.at(3 * i + 2),
           plan.longitudinal_velocity_mps->at(i), plan.acceleration_mps2->at(i),
           plan.front_wheel_angle_rad->at(i));
  }
  return message;
}

PlanningOutput from_trajectory(const Trajectory &message,
                               const std::array<double, 3> &world_from_ego) {
  if (frame_name(message.header.frame_id) != "map")
    throw std::invalid_argument("trajectory frame must be map");
  check_anchor(world_from_ego);
  const auto [x, y, yaw] = world_from_ego;
  const double c = std::cos(yaw), s = std::sin(yaw);
  const auto &points = message.points;
  std::size_t first = 0;
  if (!points.empty() && offset_ns(points.front()) == 0) {
    const auto &pose = points.front().pose;
    if (!(std::hypot(pose.position.x - x, pose.position.y - y) <= 1e-6 &&
          std::abs(relative_yaw(pose.orientation, yaw)) <= 1e-6))
      throw std::invalid_argument("time-zero pose must match the plan anchor");
    ++first;
  }
  if (first == points.size())
    throw std::invalid_argument("trajectory requires a future point");
  const auto count = points.size() - first;
  PlanningOutput plan{measurement_time(message.header.stamp),
                      offset_ns(points[first]), Array<double>({1, count, 3})};
  plan.longitudinal_velocity_mps = Array<double>({1, count});
  plan.acceleration_mps2 = Array<double>({1, count});
  plan.front_wheel_angle_rad = Array<double>({1, count});
  int64_t previous = 0;
  for (std::size_t i = 0; i < count; ++i) {
    const auto &point = points[first + i];
    const auto time = offset_ns(point);
    if (time <= previous || time - previous != plan.interval_ns)
      throw std::invalid_argument(
          "trajectory requires a uniform positive time grid");
    previous = time;
    const double dx = point.pose.position.x - x, dy = point.pose.position.y - y;
    plan.poses.set(3 * i, c * dx + s * dy);
    plan.poses.set(3 * i + 1, -s * dx + c * dy);
    plan.poses.set(3 * i + 2, relative_yaw(point.pose.orientation, yaw));
    plan.longitudinal_velocity_mps->set(i, point.longitudinal_velocity_mps);
    plan.acceleration_mps2->set(
        i, convert_acceleration(point.longitudinal_velocity_mps,
                                point.acceleration_mps2));
    plan.front_wheel_angle_rad->set(i, point.front_wheel_angle_rad);
  }
  plan.validate();
  return plan;
}

} // namespace t4scene::ros2
