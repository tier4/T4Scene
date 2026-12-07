#pragma once

#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include <t4_scene/scene.hpp>

namespace t4scene {
namespace requirements_detail {
using PresenceCheck = bool (*)(const T4Scene &);

template <auto member> bool present(const T4Scene &scene) {
  return (scene.*member).has_value();
}

inline constexpr std::pair<std::string_view, PresenceCheck> field_members[]{
    {"ego", present<&T4Scene::ego>},
    {"output", present<&T4Scene::outputs>},
    {"outputs", present<&T4Scene::outputs>},
    {"perception_output",
     [](const T4Scene &scene) {
       const auto *row = scene.outputs ? scene.outputs->find(scene) : nullptr;
       return row && row->perception_output.has_value();
     }},
    {"planning_output",
     [](const T4Scene &scene) {
       const auto *row = scene.outputs ? scene.outputs->find(scene) : nullptr;
       return row && row->planning_output.has_value();
     }},
    {"annotations", present<&T4Scene::object_annotations>},
    {"object_annotations", present<&T4Scene::object_annotations>},
    {"map", present<&T4Scene::map>},
    {"route", present<&T4Scene::routes>},
    {"traffic_lights", present<&T4Scene::traffic_lights>},
    {"cameras", present<&T4Scene::cameras>},
    {"lidar", present<&T4Scene::lidar>},
    {"goal", present<&T4Scene::goal_poses_3d>},
    {"start", present<&T4Scene::start_poses_3d>},
    {"model_data", present<&T4Scene::model_data>}};
inline PresenceCheck find_field(std::string_view name) {
  for (const auto &[field, check] : field_members) {
    if (field == name)
      return check;
  }
  return nullptr;
}
} // namespace requirements_detail

class SceneRequirements {
public:
  using Fields = std::set<std::string>;

  template <typename History = int, typename Future = int>
  explicit SceneRequirements(Fields fields = {}, Fields optional_fields = {},
                             History history_frames = 0,
                             Future future_frames = 0)
      : fields_(std::move(fields)),
        optional_fields_(std::move(optional_fields)),
        history_frames_(frame_count(history_frames)),
        future_frames_(frame_count(future_frames)) {
    for (const auto &name : requested_fields()) {
      if (!requirements_detail::find_field(name))
        throw std::invalid_argument("Unknown scene field: " + name);
    }
    for (const auto &name : fields_)
      optional_fields_.erase(name);
  }

  const Fields &fields() const { return fields_; }
  const Fields &optional_fields() const { return optional_fields_; }
  std::uint64_t history_frames() const { return history_frames_; }
  std::uint64_t future_frames() const { return future_frames_; }

  Fields requested_fields() const {
    Fields result = fields_;
    result.insert(optional_fields_.begin(), optional_fields_.end());
    return result;
  }

  // Counts reference rows on either side of the anchor and checks block
  // presence.
  void validate(const T4Scene &scene) const {
    const auto history = scene.current_index;
    if (history >= scene.size())
      throw std::invalid_argument("current_index must identify a timestamp");
    const auto future = scene.size() - history - 1;
    if (history < history_frames_ || future < future_frames_)
      throw std::invalid_argument(
          "Scene does not cover required history/future frames: history " +
          std::to_string(history) + "/" + std::to_string(history_frames_) +
          ", future " + std::to_string(future) + "/" +
          std::to_string(future_frames_) + " (available/required)");

    std::string missing;
    std::size_t missing_count = 0;
    for (const auto &name : fields_) {
      if (!requirements_detail::find_field(name)(scene)) {
        if (!missing.empty())
          missing += ", ";
        missing += name;
        ++missing_count;
      }
    }
    if (missing_count)
      throw std::invalid_argument((missing_count == 1
                                       ? "missing Scene field: "
                                       : "missing Scene fields: ") +
                                  missing);
  }

private:
  template <typename Count> static std::uint64_t frame_count(Count count) {
    static_assert(std::is_integral_v<Count> && !std::is_same_v<Count, bool>,
                  "Scene requirement frame counts must be integers");
    if constexpr (std::is_signed_v<Count>) {
      if (count < 0)
        throw std::invalid_argument(
            "Scene requirement frame counts must be nonnegative integers");
    }
    return static_cast<std::uint64_t>(count);
  }

  Fields fields_, optional_fields_;
  std::uint64_t history_frames_, future_frames_;
};

} // namespace t4scene
