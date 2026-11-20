#include "config.hpp"
#include <algorithm>
#include <charconv>
#include <limits>
#include <set>
#include <yaml-cpp/yaml.h>

namespace t4::scene::generation {
namespace {
void keys(const YAML::Node &map,
          std::initializer_list<std::string_view> allowed) {
  if (!map.IsMap())
    throw std::invalid_argument("expected a generation config mapping");
  std::set<std::string> seen;
  for (const auto &entry : map) {
    const auto key = entry.first.as<std::string>();
    if (!seen.insert(key).second ||
        std::find(allowed.begin(), allowed.end(), key) == allowed.end())
      throw std::invalid_argument("duplicate or unknown generation field: " +
                                  key);
  }
}
std::string text(const YAML::Node &map, const char *key) {
  if (!map[key].IsScalar() || map[key].Scalar().empty())
    throw std::invalid_argument(std::string("expected a nonempty value for ") +
                                key);
  return map[key].Scalar();
}
std::optional<int64_t> limit(const YAML::Node &map, const char *key) {
  if (!map[key])
    return std::nullopt;
  const auto s = text(map, key);
  int64_t n = 0;
  const auto end = s.data() + s.size();
  const auto result = std::from_chars(s.data(), end, n);
  if (result.ec != std::errc{} || result.ptr != end || n < 0)
    throw std::invalid_argument(
        std::string("expected a nonnegative integer for ") + key);
  return n;
}
Input input(const YAML::Node &root, const char *key,
            std::initializer_list<std::string_view> option_keys = {}) {
  const auto rule = root["resampling"][key];
  const auto method = text(rule, "method");
  if (const auto options = rule["options"])
    keys(options, option_keys);
  if (method == "previous") {
    keys(rule, {"method", "max_age_ns", "options"});
    return {text(root["inputs"], key),
            {Method::Previous, limit(rule, "max_age_ns"), {}}};
  }
  Method selection;
  if (method == "nearest") {
    selection = Method::Nearest;
    keys(rule, {"method", "max_delta_ns", "options"});
  } else {
    if (method == "interpolate")
      selection = Method::Interpolate;
    else if (method == "interpolate_or_hold")
      selection = Method::InterpolateOrHold;
    else if (method == "interpolate_or_hold_previous")
      selection = Method::InterpolateOrHoldPrevious;
    else
      throw std::invalid_argument("unsupported selection method: " + method);
    keys(rule, {"method", "max_delta_ns", "max_interpolation_gap_ns", "options"});
  }
  return {text(root["inputs"], key),
          {selection, limit(rule, "max_delta_ns"),
           limit(rule, "max_interpolation_gap_ns")}};
}
} // namespace
Config load_config(const std::filesystem::path &path) {
  const auto docs = YAML::LoadAllFromFile(path.string());
  if (docs.size() != 1)
    throw std::invalid_argument("expected one generation document");
  const auto &root = docs.front();
  keys(root, {"mode", "validate_scene", "frames", "inputs", "grid",
              "observations", "resampling"});
  Config c;
  const auto mode = text(root, "mode");
  if (mode != "window" && mode != "range")
    throw std::invalid_argument("mode must be window or range");
  c.window = mode == "window";
  if (root["validate_scene"]) {
    const auto value = text(root, "validate_scene");
    if (value != "true" && value != "false")
      throw std::invalid_argument("validate_scene must be true or false");
    c.validate_scene = value == "true";
  }
  keys(root["frames"], {"scene", "body"});
  c.scene_frame = frame_name(text(root["frames"], "scene"));
  c.body_frame = frame_name(text(root["frames"], "body"));
  if (c.scene_frame.empty() || c.body_frame.empty())
    throw std::invalid_argument("configured frames must have nonempty names");
  keys(root["inputs"], {"odometry", "steering", "indicator", "annotations",
                        "traffic_lights", "route", "acceleration"});
  keys(root["resampling"], {"odometry", "steering", "indicator", "annotations",
                            "traffic_lights", "route", "acceleration"});
  c.odometry = input(root, "odometry");
  if (root["inputs"]["steering"] || root["resampling"]["steering"])
    c.steering = input(root, "steering");
  std::set<std::string> topics{c.odometry.topic};
  if (c.steering && !topics.insert(c.steering->topic).second)
    throw std::invalid_argument("topics must be distinct");
  for (const std::string key : {"indicator", "annotations", "traffic_lights",
                                "route"}) {
    if (!root["inputs"][key] && !root["resampling"][key])
      continue;
    auto binding = key == "annotations"
                       ? input(root, key.c_str(), {"polygon_footprints"})
                       : input(root, key.c_str());
    if (!topics.insert(binding.topic).second)
      throw std::invalid_argument("topics must be distinct");
    if (binding.rule.method != Method::Previous &&
        binding.rule.method != Method::Nearest)
      throw std::invalid_argument(
          "discrete observations require previous or nearest: " + key);
    c.additional.emplace(key, std::move(binding));
  }
  if (root["inputs"]["acceleration"] || root["resampling"]["acceleration"]) {
    auto binding = input(root, "acceleration", {"axes"});
    if (!topics.insert(binding.topic).second)
      throw std::invalid_argument("topics must be distinct");
    c.additional.emplace("acceleration", std::move(binding));
    const auto options = root["resampling"]["acceleration"]["options"];
    if (!options || !options["axes"])
      throw std::invalid_argument(
          "an acceleration input requires resampling.acceleration.options.axes");
    const auto axes = text(options, "axes");
    if (axes == "body")
      c.acceleration_options.axes = AccelerationFrame::Body;
    else if (axes == "scene")
      c.acceleration_options.axes = AccelerationFrame::Scene;
    else
      throw std::invalid_argument(
          "resampling.acceleration.options.axes must be body or scene");
  }
  keys(root["observations"], {"visibility", "timestamp_order"});
  const auto visibility = text(root["observations"], "visibility");
  if (visibility == "all_observations")
    c.visibility = Visibility::All;
  else if (visibility == "decision_snapshot")
    c.visibility = Visibility::DecisionSnapshot;
  else if (visibility == "at_anchor")
    c.visibility = Visibility::AtAnchor;
  else
    throw std::invalid_argument("unknown visibility: " + visibility);
  const auto order = text(root["observations"], "timestamp_order");
  if (order != "sorted" && order != "received_monotonic")
    throw std::invalid_argument("unknown timestamp_order: " + order);
  c.monotonic = order == "received_monotonic";
  const auto grid = root["grid"];
  if (c.window) {
    keys(grid, {"interval_ns", "history_steps", "future_steps"});
    auto steps = [&](const char *key) {
      const auto count = limit(grid, key);
      if (!count || *count > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument(std::string("expected uint32 for ") + key);
      return static_cast<uint32_t>(*count);
    };
    c.history_steps = steps("history_steps");
    c.future_steps = steps("future_steps");
  } else {
    keys(grid, {"interval_ns", "first_row", "reference_input"});
    if (c.visibility != Visibility::All ||
        text(grid, "first_row") != "first_reference_in_range" ||
        text(grid, "reference_input") != "odometry")
      throw std::invalid_argument(
          "range requires all_observations and first reference odometry");
  }
  c.interval_ns = limit(grid, "interval_ns").value_or(0);
  if (c.interval_ns == 0)
    throw std::invalid_argument("interval_ns must be positive");
  const auto annotations_rule = root["resampling"]["annotations"];
  if (annotations_rule) {
    const auto options = annotations_rule["options"];
    if (options && options["polygon_footprints"]) {
      const auto value = text(options, "polygon_footprints");
      if (value != "true" && value != "false")
        throw std::invalid_argument(
            "resampling.annotations.options.polygon_footprints must be true or false");
      c.annotation_options.polygon_footprints = value == "true";
    }
  }
  return c;
}
} // namespace t4::scene::generation
