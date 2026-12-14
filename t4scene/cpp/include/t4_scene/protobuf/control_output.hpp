#pragma once
#include <t4_scene/control_output.hpp>
#include <t4_scene/protobuf/control_output.pb.h>

namespace t4scene::protobuf {

namespace record_io {
inline void write(const ::t4scene::ControlOutput &value,
                  ControlOutput &message) {
  message.set_timestamp_ns(value.timestamp_ns);
  message.set_steering_tire_angle_rad(value.steering_tire_angle_rad);
  message.set_velocity_mps(value.velocity_mps);
  if (value.acceleration_mps2)
    message.set_acceleration_mps2(*value.acceleration_mps2);
  if (value.steering_tire_rotation_rate_radps)
    message.set_steering_tire_rotation_rate_radps(
        *value.steering_tire_rotation_rate_radps);
  if (value.jerk_mps3)
    message.set_jerk_mps3(*value.jerk_mps3);
}

inline ::t4scene::ControlOutput read(const ControlOutput &message) {
  if (!message.has_timestamp_ns() || !message.has_steering_tire_angle_rad() ||
      !message.has_velocity_mps())
    throw std::invalid_argument(
        "control timestamp, steering angle and velocity must be present");
  ::t4scene::ControlOutput value{message.timestamp_ns(),
                                 message.steering_tire_angle_rad(),
                                 message.velocity_mps()};
  if (message.has_acceleration_mps2())
    value.acceleration_mps2 = message.acceleration_mps2();
  if (message.has_steering_tire_rotation_rate_radps())
    value.steering_tire_rotation_rate_radps =
        message.steering_tire_rotation_rate_radps();
  if (message.has_jerk_mps3())
    value.jerk_mps3 = message.jerk_mps3();
  return value;
}
} // namespace record_io

inline ControlOutput to_proto(const ::t4scene::ControlOutput &value) {
  value.validate();
  ControlOutput message;
  record_io::write(value, message);
  return message;
}

inline ::t4scene::ControlOutput from_proto(const ControlOutput &message) {
  auto value = record_io::read(message);
  value.validate();
  return value;
}

} // namespace t4scene::protobuf
