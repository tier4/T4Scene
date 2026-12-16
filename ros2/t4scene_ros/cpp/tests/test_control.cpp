#include <limits>
#include <stdexcept>
#include <t4scene_ros/control.hpp>
#include <t4scene_ros/time.hpp>

using namespace t4scene::ros2;

template <class F> void rejects(F convert) {
  try {
    convert();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid input was accepted");
}

int main() {
  t4scene::ControlOutput output{-1, 0.125, -3., 0., {}, -0.25};
  auto msg = to_control(output);
  if (msg.stamp.sec != -1 || msg.stamp.nanosec != 999999999 ||
      msg.lateral.stamp != msg.stamp || msg.longitudinal.stamp != msg.stamp)
    throw std::runtime_error("incorrect command timestamps");
  msg.lateral.stamp = stamp(2);
  msg.longitudinal.stamp = stamp(3);
  msg.lateral.steering_tire_rotation_rate = 4;
  const auto roundtrip = from_control(msg);
  if (roundtrip.timestamp_ns != -1 ||
      roundtrip.steering_tire_angle_rad != 0.125 ||
      roundtrip.velocity_mps != -3 || roundtrip.acceleration_mps2 != 0. ||
      roundtrip.steering_tire_rotation_rate_radps ||
      roundtrip.jerk_mps3 != -0.25)
    throw std::runtime_error("command presence or values changed");
  msg.stamp.nanosec = 1000000000;
  rejects([&] { from_control(msg); });
  rejects([] { stamp(std::numeric_limits<int64_t>::min()); });
  rejects([] { stamp(std::numeric_limits<int64_t>::max()); });
  output.velocity_mps = std::numeric_limits<double>::max();
  rejects([&] { to_control(output); });
  output.velocity_mps = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { to_control(output); });
}
