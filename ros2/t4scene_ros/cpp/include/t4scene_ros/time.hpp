#pragma once

#include <builtin_interfaces/msg/time.hpp>
#include <cstdint>

namespace t4scene::ros2 {
builtin_interfaces::msg::Time stamp(int64_t ns);
int64_t measurement_time(const builtin_interfaces::msg::Time &time);
} // namespace t4scene::ros2
