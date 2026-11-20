#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace t4::scene::generation {
inline std::string_view frame_name(std::string_view name) {
  const auto index = name.find_first_not_of('/');
  return index == name.npos ? std::string_view{} : name.substr(index);
}
enum class Method {
  Previous,
  Nearest,
  Interpolate,
  InterpolateOrHold,
  InterpolateOrHoldPrevious
};
enum class Visibility { DecisionSnapshot, AtAnchor, All };
// Axes of the acceleration vector, declared because headers mislabel them.
enum class AccelerationFrame { Body, Scene };
struct AccelerationOptions {
  std::optional<AccelerationFrame> axes;
};
struct Rule {
  Method method;
  std::optional<int64_t> limit_ns, gap_ns;
};
struct Input {
  std::string topic;
  Rule rule;
};
struct AnnotationOptions {
  bool polygon_footprints = true;
};
struct Config {
  int64_t interval_ns;
  uint32_t history_steps{}, future_steps{};
  bool window, monotonic;
  bool validate_scene = true;
  Visibility visibility;
  std::string scene_frame, body_frame;
  AccelerationOptions acceleration_options;
  Input odometry;
  std::optional<Input> steering;
  std::map<std::string, Input> additional;
  AnnotationOptions annotation_options;
};
Config load_config(const std::filesystem::path &);
} // namespace t4::scene::generation
