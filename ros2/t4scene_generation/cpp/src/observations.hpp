#pragma once
#include <t4scene_generation/generator.hpp>
namespace t4::scene::generation {
int64_t measurement_time(const builtin_interfaces::msg::Time &);
Annotations read_annotations(
    const autoware_perception_msgs::msg::TrackedObjects &,
    bool polygon_footprints);
void check_observation(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &);

struct RouteObservation {
  RouteData route;
  Transform3D goal;
};
RouteObservation read_route(const autoware_planning_msgs::msg::LaneletRoute &);
void pack(
    T4Scene &,
    const std::vector<const autoware_vehicle_msgs::msg::TurnIndicatorsReport *>
        &);
void pack(T4Scene &, const std::vector<const Annotations *> &);
void pack(T4Scene &, Annotations);
void pack(T4Scene &,
          const std::vector<
              const autoware_perception_msgs::msg::TrafficLightGroupArray *> &);
void pack(
    T4Scene &,
    const std::vector<const RouteObservation *> &);
} // namespace t4::scene::generation
