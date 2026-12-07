#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace t4scene::ros2::generation {
inline std::string_view frame_name(std::string_view name) {
  const auto index = name.find_first_not_of('/');
  return index == name.npos ? std::string_view{} : name.substr(index);
}
enum class Method {
  Previous,
  PreviousPerGroup,
  Nearest,
  Interpolate,
  InterpolateOrHold,
  InterpolateOrHoldPrevious,
  LatestReceived
};
enum class Visibility { DecisionSnapshot, AtAnchor, All };
enum class AccelerationFrame { Body, Scene };
struct AccelerationOptions {
  std::optional<AccelerationFrame> axes;
};
struct Rule {
  Method method;
  std::optional<int64_t> limit_ns, gap_ns;
  int64_t tolerance_ns = 0;
};
struct Input {
  std::string topic;
  Rule rule;
};
struct Config {
  int64_t interval_ns;
  uint32_t history_steps{}, future_steps{};
  bool window, monotonic;
  bool tracked_objects_as_output = false;
  bool validate_scene = true;
  Visibility visibility;
  std::string scene_frame, body_frame;
  AccelerationOptions acceleration_options;
  Input odometry;
  std::optional<Input> steering;
  std::map<std::string, Input> additional;
};
Config parse_config(const std::string &yaml);
Config load_config(const std::filesystem::path &);
} // namespace t4scene::ros2::generation
