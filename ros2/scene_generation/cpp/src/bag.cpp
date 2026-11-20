#include <map>
#include <rclcpp/logging.hpp>
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <t4scene_ros2/generator.hpp>

namespace t4::scene::ros2 {
namespace {
template <class Msg>
void ingest(SceneBuilder &b, const rosbag2_storage::SerializedBagMessage &m) {
  Msg msg;
  try {
    // A CDR stream starts with four bytes of encapsulation metadata.
    if (!m.serialized_data || !m.serialized_data->buffer ||
        m.serialized_data->buffer_length < 4)
      throw std::runtime_error("truncated CDR header");
    rclcpp::SerializedMessage serialized(*m.serialized_data);
    rclcpp::Serialization<Msg>().deserialize_message(&serialized, &msg);
  } catch (const std::runtime_error &error) {
    RCLCPP_WARN(rclcpp::get_logger("t4scene_scene_generation"),
                "Skipped unreadable message on %s received at %lld ns: %s",
                m.topic_name.c_str(), static_cast<long long>(m.time_stamp),
                error.what());
    return;
  }
  b.ingest(msg, m.time_stamp);
}
} // namespace
std::unique_ptr<SceneBuilder>
open_bag(const std::filesystem::path &bag, const std::filesystem::path &config) {
  auto builder = std::make_unique<SceneBuilder>(config);
  rosbag2_cpp::Reader reader;
  reader.open(bag.string());
  rosbag2_storage::StorageFilter filter;
  using Read =
      void (*)(SceneBuilder &, const rosbag2_storage::SerializedBagMessage &);
  struct Binding {
    const char *component, *type;
    Read read;
  };
  const Binding bindings[] = {
      {"odometry", "nav_msgs/msg/Odometry", &ingest<nav_msgs::msg::Odometry>},
      {"steering", "autoware_vehicle_msgs/msg/SteeringReport",
       &ingest<autoware_vehicle_msgs::msg::SteeringReport>},
      {"indicator", "autoware_vehicle_msgs/msg/TurnIndicatorsReport",
       &ingest<autoware_vehicle_msgs::msg::TurnIndicatorsReport>},
      {"annotations", "autoware_perception_msgs/msg/TrackedObjects",
       &ingest<autoware_perception_msgs::msg::TrackedObjects>},
      {"traffic_lights", "autoware_perception_msgs/msg/TrafficLightGroupArray",
       &ingest<autoware_perception_msgs::msg::TrafficLightGroupArray>},
      {"route", "autoware_planning_msgs/msg/LaneletRoute",
       &ingest<autoware_planning_msgs::msg::LaneletRoute>},
      {"acceleration", "geometry_msgs/msg/AccelWithCovarianceStamped",
       &ingest<geometry_msgs::msg::AccelWithCovarianceStamped>},
  };
  std::map<std::string, Read> readers;
  for (const auto &binding : bindings) {
    const auto name = builder->topic(binding.component);
    if (name.empty())
      continue;
    for (const auto &t : reader.get_all_topics_and_types()) {
      if (t.name != name)
        continue;
      if (t.type != binding.type || t.serialization_format != "cdr")
        throw std::invalid_argument(
            "unexpected type or serialization format on " + name);
      readers.emplace(name, binding.read);
      filter.topics.push_back(name);
    }
  }
  if (!readers.count(builder->topic("odometry")))
    throw std::invalid_argument("odometry topic missing from bag: " +
                                builder->topic("odometry"));
  reader.set_filter(filter);
  while (reader.has_next()) {
    auto message = reader.read_next();
    readers.at(message->topic_name)(*builder, *message);
  }
  return builder;
}
} // namespace t4::scene::ros2
