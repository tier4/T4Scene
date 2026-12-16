#pragma once

#include <autoware_control_msgs/msg/control.hpp>
#include <t4_scene/control_output.hpp>

namespace t4scene::ros2 {
autoware_control_msgs::msg::Control to_control(const ControlOutput &);
ControlOutput from_control(const autoware_control_msgs::msg::Control &);
} // namespace t4scene::ros2
