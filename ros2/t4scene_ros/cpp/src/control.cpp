#include "numeric.hpp"
#include <t4scene_ros/control.hpp>
#include <t4scene_ros/time.hpp>

namespace t4scene::ros2 {
using autoware_control_msgs::msg::Control;

Control to_control(const ControlOutput &output) {
  output.validate();
  Control msg;
  auto &lat = msg.lateral;
  auto &lon = msg.longitudinal;
  lat.stamp = lon.stamp = msg.stamp = stamp(output.timestamp_ns);
  lat.steering_tire_angle =
      checked_float(output.steering_tire_angle_rad, "steering tire angle");
  lon.velocity = checked_float(output.velocity_mps, "velocity");
  if (output.acceleration_mps2) {
    lon.acceleration = checked_float(*output.acceleration_mps2, "acceleration");
    lon.is_defined_acceleration = true;
  }
  if (output.steering_tire_rotation_rate_radps) {
    lat.steering_tire_rotation_rate =
        checked_float(*output.steering_tire_rotation_rate_radps,
                      "steering tire rotation rate");
    lat.is_defined_steering_tire_rotation_rate = true;
  }
  if (output.jerk_mps3) {
    lon.jerk = checked_float(*output.jerk_mps3, "jerk");
    lon.is_defined_jerk = true;
  }
  return msg;
}

ControlOutput from_control(const Control &msg) {
  const auto &lat = msg.lateral;
  const auto &lon = msg.longitudinal;
  ControlOutput output{measurement_time(msg.stamp), lat.steering_tire_angle,
                       lon.velocity};
  if (lon.is_defined_acceleration)
    output.acceleration_mps2 = lon.acceleration;
  if (lat.is_defined_steering_tire_rotation_rate)
    output.steering_tire_rotation_rate_radps = lat.steering_tire_rotation_rate;
  if (lon.is_defined_jerk)
    output.jerk_mps3 = lon.jerk;
  output.validate();
  return output;
}
} // namespace t4scene::ros2
