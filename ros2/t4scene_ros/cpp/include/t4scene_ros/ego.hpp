#pragma once

#include <autoware_vehicle_msgs/msg/steering_report.hpp>
#include <geometry_msgs/msg/accel_with_covariance_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <string>
#include <t4_scene/scene_types.hpp>
#include <t4scene_ros/frames.hpp>

namespace t4scene::ros2 {
// Each reader returns only the observations carried by its message.
EgoStatus from_odometry(const nav_msgs::msg::Odometry &,
                        const std::string &scene_frame = "map",
                        const std::string &body_frame = "base_link");
// A planar map pose overrides the Scene pose. The twist still uses the
// orientation in ego to recover body x/y velocity and yaw rate.
nav_msgs::msg::Odometry
to_odometry(const EgoStatus &, std::optional<Pose2D> world_from_ego = {},
            const std::string &scene_frame = "map",
            const std::string &body_frame = "base_link");

EgoStatus
from_steering_report(const autoware_vehicle_msgs::msg::SteeringReport &);
autoware_vehicle_msgs::msg::SteeringReport
to_steering_report(const EgoStatus &);

// Body-axis measurements require a pose at the acceleration timestamp.
EgoStatus
from_acceleration(const geometry_msgs::msg::AccelWithCovarianceStamped &,
                  const std::optional<EgoStatus> &odometry = {},
                  const std::string &scene_frame = "map",
                  const std::string &body_frame = "base_link");
// The selected axes determine both the rotation and the header frame.
geometry_msgs::msg::AccelWithCovarianceStamped
to_acceleration(const EgoStatus &, bool planar = false,
                AccelerationFrame axes = AccelerationFrame::Body,
                const std::string &scene_frame = "map",
                const std::string &body_frame = "base_link");
} // namespace t4scene::ros2
