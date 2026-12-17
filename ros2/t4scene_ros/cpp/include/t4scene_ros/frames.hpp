#pragma once
#include <string_view>

namespace t4scene::ros2 {
inline std::string_view frame_name(std::string_view name) {
  const auto index = name.find_first_not_of('/');
  return index == name.npos ? std::string_view{} : name.substr(index);
}
enum class AccelerationFrame { Body, Scene };
} // namespace t4scene::ros2
