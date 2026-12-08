#pragma once
#include <functional>
#include <optional>
#include <t4scene_generation/generator.hpp>
namespace t4scene::ros2::generation {
int64_t measurement_time(const builtin_interfaces::msg::Time &);
void validate_box_expansion(const BoxExpansion &);
using TrackPosition = std::array<double, 2>;
using TrackId = std::array<uint8_t, 16>;
using TrackPositions = std::vector<std::pair<TrackId, TrackPosition>>;
using PreviousTrackPosition =
    std::function<std::optional<TrackPosition>(const TrackId &)>;
struct BufferedAnnotations {
  PerceptionOutput output;
  // Raw XY positions, ordered by track ID and owned by this snapshot.
  TrackPositions source_positions;
};
PerceptionOutput
read_perception(const autoware_perception_msgs::msg::TrackedObjects &,
                 const BoxExpansion &, const PreviousTrackPosition & = {},
                 TrackPositions *source_positions = nullptr);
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
// Per row, messages newest first. Each group comes from its newest message.
void pack(T4Scene &,
          const std::vector<std::vector<
              const autoware_perception_msgs::msg::TrafficLightGroupArray *>> &);
void pack(
    T4Scene &,
    const std::vector<const RouteObservation *> &);
} // namespace t4scene::ros2::generation
