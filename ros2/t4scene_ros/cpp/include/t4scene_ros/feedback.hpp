#pragma once

#include <stdexcept>
#include <t4scene_ros/ego.hpp>
#include <tuple>

namespace t4scene::ros2 {
using EgoFeedback = std::tuple<nav_msgs::msg::Odometry,
                               autoware_vehicle_msgs::msg::SteeringReport,
                               geometry_msgs::msg::AccelWithCovarianceStamped>;

// The controller needs all three measurements at its decision time.
inline EgoFeedback to_ego_feedback(const EgoStatus &ego,
                                   const Pose2D &world_from_ego,
                                   int64_t timestamp_ns) {
  if (ego.odometry_timestamp_ns != timestamp_ns ||
      ego.acceleration_timestamp_ns != timestamp_ns ||
      ego.tire_steering_timestamp_ns != timestamp_ns)
    throw std::invalid_argument("odometry, acceleration and tire steering must "
                                "be aligned to the decision time");
  return {to_odometry(ego, world_from_ego), to_steering_report(ego),
          to_acceleration(ego, true)};
}

inline EgoStatus from_ego_feedback(
    const nav_msgs::msg::Odometry &odometry,
    const autoware_vehicle_msgs::msg::SteeringReport &steering,
    const geometry_msgs::msg::AccelWithCovarianceStamped &acceleration) {
  auto ego = from_odometry(odometry);
  const auto tire = from_steering_report(steering);
  const auto accel = from_acceleration(acceleration, ego);
  if (tire.tire_steering_timestamp_ns != ego.odometry_timestamp_ns ||
      accel.acceleration_timestamp_ns != ego.odometry_timestamp_ns)
    throw std::invalid_argument("feedback measurements must be aligned");
  ego.tire_steering_angle = tire.tire_steering_angle;
  ego.tire_steering_timestamp_ns = tire.tire_steering_timestamp_ns;
  ego.ego_acceleration_3d = accel.ego_acceleration_3d;
  ego.acceleration_timestamp_ns = accel.acceleration_timestamp_ns;
  return ego;
}
} // namespace t4scene::ros2
