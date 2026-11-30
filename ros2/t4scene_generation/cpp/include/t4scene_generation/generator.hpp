#pragma once

#include <array>
#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <autoware_vehicle_msgs/msg/steering_report.hpp>
#include <autoware_vehicle_msgs/msg/turn_indicators_report.hpp>
#include <cstdint>
#include <filesystem>
#include <geometry_msgs/msg/accel_with_covariance_stamped.hpp>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <string>
#include <t4_scene/scene.hpp>
#include <vector>

namespace t4scene::ros2::generation {

struct WindowWithRoute {
  T4Scene scene;
  autoware_planning_msgs::msg::LaneletRoute::ConstSharedPtr active_route;
};

// A builder owns the observations of one recording or one live clock epoch.
class SceneBuilder {
public:
  explicit SceneBuilder(const std::filesystem::path &config);
  // Reuse a window profile with a different future horizon, for example 0
  // when making a live decision. The history and resampling rules stay fixed.
  SceneBuilder(const std::filesystem::path &config, uint32_t future_steps);
  ~SceneBuilder();

  // Admit one message to its configured input. False means it was discarded.
  // Messages for unconfigured inputs are discarded.
  // Invalid observations are logged and never enter the buffer.
  bool ingest(const nav_msgs::msg::Odometry &, int64_t received_ns);
  bool ingest(const autoware_vehicle_msgs::msg::SteeringReport &,
              int64_t received_ns);
  bool ingest(const autoware_vehicle_msgs::msg::TurnIndicatorsReport &,
              int64_t received_ns);
  bool ingest(const autoware_perception_msgs::msg::TrackedObjects &,
              int64_t received_ns);
  bool ingest(const autoware_perception_msgs::msg::TrafficLightGroupArray &,
              int64_t received_ns);
  bool ingest(const autoware_planning_msgs::msg::LaneletRoute &,
              int64_t received_ns);
  bool ingest(const geometry_msgs::msg::AccelWithCovarianceStamped &,
              int64_t received_ns);

  // Convert one measurement at its own timestamp for irregular-time consumers.
  T4Scene convert(const nav_msgs::msg::Odometry &) const;
  T4Scene convert(const autoware_vehicle_msgs::msg::SteeringReport &) const;
  T4Scene
  convert(const autoware_vehicle_msgs::msg::TurnIndicatorsReport &) const;
  T4Scene convert(const autoware_perception_msgs::msg::TrackedObjects &) const;
  T4Scene
  convert(const autoware_perception_msgs::msg::TrafficLightGroupArray &) const;
  T4Scene convert(const autoware_planning_msgs::msg::LaneletRoute &) const;
  T4Scene convert(const geometry_msgs::msg::AccelWithCovarianceStamped &) const;

  T4Scene
  build_window(int64_t anchor_ns, SceneMetadata metadata,
               std::optional<int64_t> received_through_ns = std::nullopt) const;
  // Return the source route selected at the current row of this same window.
  WindowWithRoute build_window_with_route(
      int64_t anchor_ns, SceneMetadata metadata,
      std::optional<int64_t> received_through_ns = std::nullopt) const;
  // Use the recorded receipt of the exact odometry anchor to limit what is
  // visible through the current row. Future rows use the full recording.
  T4Scene build_recorded_window(int64_t anchor_ns, SceneMetadata metadata) const;
  T4Scene build_latest_window(SceneMetadata metadata) const;
  // An omitted bound uses the extent of the reference measurements.
  T4Scene build_range(SceneMetadata metadata,
                      std::optional<int64_t> start_ns = std::nullopt,
                      std::optional<int64_t> end_ns = std::nullopt) const;
  // Window history span plus the largest bounded resampling lookback.
  // Unbounded rules depend on the observations the caller keeps.
  int64_t window_retention_ns() const;
  // The caller chooses a watermark before the earliest support it still needs.
  void discard_before(int64_t measurement_ns);
  // Advance a live received_monotonic window. Keep one preceding sample for
  // unbounded previous rules. Build subsequent windows after this poll, with
  // receipt cutoffs that include the observations already received.
  void prune_window(int64_t anchor_ns);
  void reset();
  // Match a regular sequence of requests to distinct preceding odometry stamps.
  std::vector<int64_t>
  window_anchors(std::optional<int64_t> interval_ns = {}) const;
  // Accepted observations before resampling, in increasing timestamp order.
  // For a receipt-ordered route, this returns the receipt timestamps.
  std::vector<int64_t>
  observation_timestamps_ns(const std::string &component) const;
  // XYZ positions in the configured scene frame, aligned with odometry
  // timestamps.
  std::vector<std::array<double, 3>> odometry_positions() const;
  // Returns an empty string for an unconfigured input. An unknown component
  // name throws std::invalid_argument.
  std::string topic(const std::string &component) const;

private:
  void prune_before(int64_t cutoff, bool keep_previous);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Load a recording into a fresh builder using recorder timestamps.
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config);

} // namespace t4scene::ros2::generation
