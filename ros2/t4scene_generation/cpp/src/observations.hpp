#pragma once
#include <functional>
#include <optional>
#include <t4scene_generation/generator.hpp>
namespace t4scene::ros2::generation {
int64_t measurement_time(const builtin_interfaces::msg::Time &);
void validate_box_expansion(const BoxExpansion &);
using TrackPosition = std::array<double, 2>;
using PreviousTrackPosition =
    std::function<std::optional<TrackPosition>(const std::string &)>;
struct BufferedTracks {
  PerceptionOutput output;
  // Indexed like output.boxes, populated only when expansion shifts a center.
  std::vector<TrackPosition> raw_box_positions;
  std::optional<TrackPosition> raw_position(const std::string &id) const;
};
PerceptionOutput
read_perception(const autoware_perception_msgs::msg::TrackedObjects &,
                 const BoxExpansion &, const PreviousTrackPosition & = {},
                 std::vector<TrackPosition> *raw_box_positions = nullptr);
void check_observation(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &);

struct RouteObservation {
  RouteData route;
  Transform3D goal;
  // Unset when the message carries no usable start pose.
  std::optional<Transform3D> start;
  autoware_planning_msgs::msg::LaneletRoute::ConstSharedPtr source;
};
RouteObservation read_route(const autoware_planning_msgs::msg::LaneletRoute &);
void pack(
    T4Scene &,
    const std::vector<const autoware_vehicle_msgs::msg::TurnIndicatorsReport *>
        &);
void pack_tracks(T4Scene &, const std::vector<const PerceptionOutput *> &,
                 bool as_output, bool current_only, PerceptionOutputs *outputs);
void pack(T4Scene &,
          const std::vector<
              const autoware_perception_msgs::msg::TrafficLightGroupArray *> &);
struct TimedLightGroup {
  const autoware_perception_msgs::msg::TrafficLightGroup *group;
  int64_t timestamp_ns;
};
struct SelectedLightRow {
  const autoware_perception_msgs::msg::TrafficLightGroupArray *newest{};
  std::vector<TimedLightGroup> groups;
};
void pack(T4Scene &, const std::vector<SelectedLightRow> &);
void pack(
    T4Scene &,
    const std::vector<const RouteObservation *> &);
} // namespace t4scene::ros2::generation
