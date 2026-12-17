#pragma once

#include <cmath>
#include <geometry_msgs/msg/pose.hpp>
#include <stdexcept>
#include <t4_scene/scene_types.hpp>

namespace t4scene::ros2 {
inline void check_planar_pose(const Pose2D &pose, const char *error) {
  for (double value : pose)
    if (!std::isfinite(value))
      throw std::invalid_argument(error);
}

inline void write_planar_pose(geometry_msgs::msg::Pose &target,
                              const Pose2D &pose) {
  check_planar_pose(pose, "non-finite planar map pose");
  const auto [x, y, yaw] = pose;
  target.position.x = x;
  target.position.y = y;
  target.orientation.z = std::sin(yaw / 2);
  target.orientation.w = std::cos(yaw / 2);
}
} // namespace t4scene::ros2
