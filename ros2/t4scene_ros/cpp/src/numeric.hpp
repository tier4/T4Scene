#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace t4scene::ros2 {
inline float checked_float(double value, const char *field) {
  if (!(std::abs(value) <= std::numeric_limits<float>::max()))
    throw std::invalid_argument(std::string(field) +
                                " must fit a finite ROS float32");
  return static_cast<float>(value);
}
} // namespace t4scene::ros2
