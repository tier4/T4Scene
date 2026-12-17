#pragma once

#include <array>
#include <autoware_planning_msgs/msg/trajectory.hpp>
#include <optional>
#include <t4_scene/planning_output.hpp>

namespace t4scene::ros2 {

// The anchor is (map x, map y, yaw) at the plan timestamp. Optional initial
// motion (speed, acceleration, front wheel angle) adds a point at that time.
autoware_planning_msgs::msg::Trajectory to_trajectory(
    const PlanningOutput &plan, const std::array<double, 3> &world_from_ego,
    const std::optional<std::array<double, 3>> &initial_motion = std::nullopt);

// Recover one uniformly sampled candidate in the anchor's vehicle axes.
// A matching time-zero point, height, lateral velocity, heading rate and
// rear wheel angle have no corresponding plan entries.
PlanningOutput
from_trajectory(const autoware_planning_msgs::msg::Trajectory &message,
                const std::array<double, 3> &world_from_ego);

} // namespace t4scene::ros2
