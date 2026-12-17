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
#include <map>
#include <memory>
#include <nav_msgs/msg/odometry.hpp>
#include <optional>
#include <string>
#include <type_traits>
#include <t4_scene/scene.hpp>
#include <utility>
#include <vector>

namespace t4scene::ros2::generation {

// ROS ObjectClassification label -> (total width added, front extension), in
// metres.
using BoxExpansion = std::map<uint8_t, std::pair<double, double>>;
// Single-message conversions collapse exact copies of a track. Conflicting
// entries for one ID throw std::invalid_argument.
PerceptionOutput convert_perception_output(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    const BoxExpansion &box_expansion = {},
    const std::optional<Transform3D> &scene_from_message = std::nullopt);
Objects convert_tracked_objects(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    const BoxExpansion &box_expansion = {},
    const std::optional<Transform3D> &scene_from_message = std::nullopt);

struct SceneWithOutputs {
  T4Scene scene;
  PerceptionOutputs outputs;
};

struct WindowWithRoute {
  T4Scene scene;
  // The selected ROS message, with its header stamp on the Scene clock.
  autoware_planning_msgs::msg::LaneletRoute::ConstSharedPtr active_route;
};

// A builder owns the observations of one recording or one live clock epoch.
class SceneBuilder {
public:
  explicit SceneBuilder(const std::filesystem::path &config);
  SceneBuilder(const std::filesystem::path &config, BoxExpansion box_expansion);
  static std::unique_ptr<SceneBuilder>
  from_yaml(const std::string &yaml, BoxExpansion box_expansion = {});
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

  // Each generated Scene gets a fresh UUIDv4 when its metadata has no ID.
  // Convert one measurement at its own timestamp for irregular-time consumers.
  T4Scene convert(const nav_msgs::msg::Odometry &,
                  SceneMetadata meta = {}) const;
  T4Scene convert(const autoware_vehicle_msgs::msg::SteeringReport &,
                  SceneMetadata meta = {}) const;
  T4Scene convert(const autoware_vehicle_msgs::msg::TurnIndicatorsReport &,
                  SceneMetadata meta = {}) const;
  T4Scene convert(const autoware_perception_msgs::msg::TrackedObjects &msg,
                  SceneMetadata meta = {},
                  bool include_annotations = true) const;
  // Keep convert(msg, false) without letting a braced scene ID bind to bool.
  template <class B, std::enable_if_t<std::is_same_v<B, bool>, int> = 0>
  T4Scene convert(const autoware_perception_msgs::msg::TrackedObjects &msg,
                  B include_annotations) const {
    return convert(msg, SceneMetadata{}, include_annotations);
  }
  SceneWithOutputs
  convert_with_outputs(const autoware_perception_msgs::msg::TrackedObjects &msg,
                       SceneMetadata meta = {},
                       bool include_annotations = true) const;
  T4Scene convert(const autoware_perception_msgs::msg::TrafficLightGroupArray &,
                  SceneMetadata meta = {}) const;
  T4Scene convert(const autoware_planning_msgs::msg::LaneletRoute &,
                  SceneMetadata meta = {}) const;
  T4Scene convert(const geometry_msgs::msg::AccelWithCovarianceStamped &,
                  SceneMetadata meta = {}) const;

  T4Scene build_window(int64_t anchor, SceneMetadata meta = {},
                       std::optional<int64_t> received_through = std::nullopt,
                       bool include_annotations = true) const;
  SceneWithOutputs build_window_with_outputs(
      int64_t anchor, SceneMetadata meta = {},
      std::optional<int64_t> received_through = std::nullopt,
      bool include_annotations = true) const;
  // Return the source route selected at the current row of this same window.
  WindowWithRoute build_window_with_route(
      int64_t anchor, SceneMetadata meta = {},
      std::optional<int64_t> received_through = std::nullopt,
      bool include_annotations = true) const;
  // Apply the receipt cutoff only to history and current rows, in addition
  // to the profile's visibility rules. If omitted, use the receipt of the
  // exact odometry anchor, choosing the latest receipt among accepted
  // samples with that measurement time.
  T4Scene
  build_recorded_window(int64_t anchor, SceneMetadata meta = {},
                        std::optional<int64_t> received_through = std::nullopt,
                        bool include_annotations = true) const;
  SceneWithOutputs build_recorded_window_with_outputs(
      int64_t anchor, SceneMetadata meta = {},
      std::optional<int64_t> received_through = std::nullopt,
      bool include_annotations = true) const;
  // Also return the ROS route selected at the recorded current row.
  WindowWithRoute build_recorded_window_with_route(
      int64_t anchor, SceneMetadata meta = {},
      std::optional<int64_t> received_through = std::nullopt,
      bool include_annotations = true) const;
  T4Scene build_latest_window(SceneMetadata meta = {},
                              bool include_annotations = true) const;
  SceneWithOutputs build_latest_window_with_outputs(
      SceneMetadata meta = {}, bool include_annotations = true) const;
  // An omitted bound uses the extent of the reference measurements.
  T4Scene build_range(SceneMetadata meta = {},
                      std::optional<int64_t> start = std::nullopt,
                      std::optional<int64_t> end = std::nullopt,
                      bool include_annotations = true) const;
  SceneWithOutputs
  build_range_with_outputs(SceneMetadata meta = {},
                           std::optional<int64_t> start = std::nullopt,
                           std::optional<int64_t> end = std::nullopt,
                           bool include_annotations = true) const;
  // Window history span plus the largest bounded resampling lookback.
  // Unbounded rules depend on the observations the caller keeps.
  int64_t window_retention_ns() const;
  // The caller chooses a watermark before the earliest support it still needs.
  void discard_before(int64_t measurement_ns);
  void reset();
  // Match a regular sequence of requests to distinct preceding odometry stamps.
  std::vector<int64_t>
  window_anchors(std::optional<int64_t> interval_ns = {}) const;
  // Sorted, unique timestamps of accepted observations before resampling.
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
  T4Scene convert_impl(const autoware_perception_msgs::msg::TrackedObjects &msg,
                       SceneMetadata meta, bool include_annotations,
                       PerceptionOutputs *outputs) const;
  T4Scene build_window_impl(int64_t anchor, SceneMetadata meta,
                            std::optional<int64_t> received_through,
                            bool include_annotations,
                            PerceptionOutputs *outputs) const;
  WindowWithRoute
  build_window_with_route_impl(int64_t anchor, SceneMetadata meta,
                               std::optional<int64_t> received_through,
                               bool include_annotations,
                               PerceptionOutputs *outputs) const;
  T4Scene build_recorded_window_impl(int64_t anchor, SceneMetadata meta,
                                     std::optional<int64_t> received_through,
                                     bool include_annotations,
                                     PerceptionOutputs *outputs) const;
  WindowWithRoute
  build_recorded_window_with_route_impl(int64_t anchor, SceneMetadata meta,
                                        std::optional<int64_t> received_through,
                                        bool include_annotations,
                                        PerceptionOutputs *outputs) const;
  T4Scene build_latest_window_impl(SceneMetadata meta,
                                   bool include_annotations,
                                   PerceptionOutputs *outputs) const;
  T4Scene build_range_impl(SceneMetadata meta, std::optional<int64_t> start,
                           std::optional<int64_t> end,
                           bool include_annotations,
                           PerceptionOutputs *outputs) const;
  friend void load_bag(SceneBuilder &, const std::filesystem::path &, int64_t);
  void prepare_recording();
  struct Impl;
  explicit SceneBuilder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Load a recording into a fresh builder using recorder timestamps.
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config);

std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config,
                                       BoxExpansion box_expansion);

// Subtract the bag clock's offset from measurement and receipt times before
// ingestion. All subsequent builder operations use the resulting Scene clock.
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config,
                                       BoxExpansion box_expansion,
                                       int64_t clock_offset_ns);

} // namespace t4scene::ros2::generation
