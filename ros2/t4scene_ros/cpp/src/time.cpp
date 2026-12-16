#include <t4scene_ros/time.hpp>

#include <limits>
#include <stdexcept>

namespace t4scene::ros2 {
namespace {
constexpr int64_t ns_per_second = 1'000'000'000;
}

builtin_interfaces::msg::Time stamp(int64_t ns) {
  auto seconds = ns / ns_per_second;
  auto remainder = ns % ns_per_second;
  if (remainder < 0) {
    --seconds;
    remainder += ns_per_second;
  }
  if (seconds < std::numeric_limits<int32_t>::min() ||
      seconds > std::numeric_limits<int32_t>::max())
    throw std::invalid_argument("timestamp outside ROS Time range");
  builtin_interfaces::msg::Time time;
  time.sec = static_cast<int32_t>(seconds);
  time.nanosec = static_cast<uint32_t>(remainder);
  return time;
}

int64_t measurement_time(const builtin_interfaces::msg::Time &time) {
  if (time.nanosec >= ns_per_second)
    throw std::invalid_argument("invalid ROS nanoseconds");
  return time.sec * ns_per_second + time.nanosec;
}
} // namespace t4scene::ros2
