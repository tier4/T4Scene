#include "checks.hpp"
#include <limits>
#include <t4scene_ros/control.hpp>
#include <t4scene_ros/time.hpp>

using namespace t4scene::ros2;

int main() {
  t4scene::ControlOutput output{-1, 0.125, -3., 0., {}, -0.25};
  auto msg = to_control(output);
  check(msg.stamp.sec == -1 && msg.stamp.nanosec == 999999999 &&
            msg.lateral.stamp == msg.stamp &&
            msg.longitudinal.stamp == msg.stamp,
        "incorrect command timestamps");
  msg.lateral.stamp = stamp(2);
  msg.longitudinal.stamp = stamp(3);
  msg.lateral.steering_tire_rotation_rate = 4;
  const auto roundtrip = from_control(msg);
  check(roundtrip.timestamp_ns == -1 &&
            roundtrip.steering_tire_angle_rad == 0.125 &&
            roundtrip.velocity_mps == -3 && roundtrip.acceleration_mps2 == 0. &&
            !roundtrip.steering_tire_rotation_rate_radps &&
            roundtrip.jerk_mps3 == -0.25,
        "command presence or values changed");
  msg.stamp.nanosec = 1000000000;
  rejects([&] { from_control(msg); }, "accepted invalid nanoseconds");
  rejects([] { stamp(std::numeric_limits<int64_t>::min()); },
          "timestamp underflow");
  rejects([] { stamp(std::numeric_limits<int64_t>::max()); },
          "timestamp overflow");
  output.velocity_mps = std::numeric_limits<double>::max();
  rejects([&] { to_control(output); }, "accepted float32 overflow");
  output.velocity_mps = std::numeric_limits<double>::quiet_NaN();
  rejects([&] { to_control(output); }, "accepted NaN velocity");
}
