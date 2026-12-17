#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <rclcpp/logging.hpp>
#include <rclcpp/serialization.hpp>
#include <rosbag2_compression/compression_options.hpp>
#include <rosbag2_compression/sequential_compression_reader.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/metadata_io.hpp>
#include <t4scene_generation/generator.hpp>
#include <t4scene_ros/time.hpp>

namespace t4scene::ros2::generation {
namespace {
class TemporaryBagDirectory {
public:
  TemporaryBagDirectory() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "t4scene-bag-XXXXXX")
            .string();
    if (!mkdtemp(pattern.data()))
      throw std::runtime_error("cannot create temporary directory for rosbag");
    path_ = std::move(pattern);
  }

  TemporaryBagDirectory(const TemporaryBagDirectory &) = delete;
  TemporaryBagDirectory &operator=(const TemporaryBagDirectory &) = delete;
  ~TemporaryBagDirectory() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
  }

  const auto &path() const { return path_; }

private:
  std::filesystem::path path_;
};

// Humble's file decompressor writes beside each source file. Point it to
// temporary links so the original recording can be opened read-only.
void stage_file_compressed_bag(const std::filesystem::path &bag,
                               const std::filesystem::path &staging,
                               rosbag2_storage::BagMetadata metadata,
                               rosbag2_storage::MetadataIo &metadata_io) {
  const auto bag_path = std::filesystem::absolute(bag).lexically_normal();
  const auto base = metadata.version < 4 ? bag_path.parent_path() : bag_path;
  std::map<std::string, std::string> staged_paths;
  for (auto &file : metadata.relative_file_paths) {
    auto source = base / file;
    if (metadata.version == 4 && !std::filesystem::exists(source))
      source = bag_path / source.filename();
    const auto link = staging / (std::to_string(staged_paths.size()) + "-" +
                                 source.stem().string() + ".compressed");
    const auto [it, inserted] = staged_paths.emplace(file, link.string());
    if (inserted)
      std::filesystem::create_symlink(source, link);
    file = it->second;
  }
  for (auto &file : metadata.files)
    if (const auto it = staged_paths.find(file.path); it != staged_paths.end())
      file.path = it->second;
  metadata_io.write_metadata(staging.string(), metadata);
}

template <class BagMessage>
auto bag_receipt_time(const BagMessage &message, int)
    -> decltype(message.recv_timestamp) {
  return message.recv_timestamp;
}
template <class BagMessage>
auto bag_receipt_time(const BagMessage &message, long)
    -> decltype(message.time_stamp) {
  return message.time_stamp;
}

int64_t scene_time(int64_t time, int64_t offset) {
  const __int128 shifted = __int128(time) - offset;
  if (shifted < std::numeric_limits<int64_t>::min() ||
      shifted > std::numeric_limits<int64_t>::max())
    throw std::overflow_error("bag clock offset exceeds int64 nanoseconds");
  return static_cast<int64_t>(shifted);
}

template <class Msg> auto &message_stamp(Msg &msg) {
  if constexpr (std::is_same_v<Msg,
                               autoware_vehicle_msgs::msg::SteeringReport> ||
                std::is_same_v<
                    Msg, autoware_vehicle_msgs::msg::TurnIndicatorsReport> ||
                std::is_same_v<
                    Msg, autoware_perception_msgs::msg::TrafficLightGroupArray>)
    return msg.stamp;
  else
    return msg.header.stamp;
}

template <class Msg>
void ingest(SceneBuilder &b, const rosbag2_storage::SerializedBagMessage &m,
            int64_t clock_offset_ns) {
  const auto received_ns = bag_receipt_time(m, 0);
  Msg msg;
  try {
    // A CDR stream starts with four bytes of encapsulation metadata.
    if (!m.serialized_data || !m.serialized_data->buffer ||
        m.serialized_data->buffer_length < 4)
      throw std::runtime_error("truncated CDR header");
    rclcpp::SerializedMessage serialized(*m.serialized_data);
    rclcpp::Serialization<Msg>().deserialize_message(&serialized, &msg);
  } catch (const std::runtime_error &error) {
    RCLCPP_WARN(rclcpp::get_logger("t4scene_generation"),
                "Skipped unreadable message on %s received at %lld ns: %s",
                m.topic_name.c_str(), static_cast<long long>(received_ns),
                error.what());
    return;
  }
  if (clock_offset_ns != 0) {
    auto &time = message_stamp(msg);
    // Leave malformed stamps for the usual ingestion checks. A valid stamp
    // shifted outside the representable range must fail the whole read.
    if (time.nanosec < 1'000'000'000)
      time = stamp(scene_time(measurement_time(time), clock_offset_ns));
  }
  b.ingest(msg, scene_time(received_ns, clock_offset_ns));
}
} // namespace
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config) {
  return open_bag(bag, config, {});
}
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config,
                                       BoxExpansion expansion) {
  return open_bag(bag, config, std::move(expansion), 0);
}
std::unique_ptr<SceneBuilder> open_bag(const std::filesystem::path &bag,
                                       const std::filesystem::path &config,
                                       BoxExpansion expansion,
                                       int64_t clock_offset_ns) {
  auto builder = std::make_unique<SceneBuilder>(config, std::move(expansion));
  load_bag(*builder, bag, clock_offset_ns);
  return builder;
}

void load_bag(SceneBuilder &builder, const std::filesystem::path &bag,
              int64_t clock_offset_ns) {
  auto uri = bag.string();
  rosbag2_storage::MetadataIo metadata_io;
  auto compression = rosbag2_compression::CompressionMode::NONE;
  std::optional<TemporaryBagDirectory> staging;
  if (metadata_io.metadata_file_exists(uri)) {
    auto metadata = metadata_io.read_metadata(uri);
    if (!metadata.compression_mode.empty())
      compression = rosbag2_compression::compression_mode_from_string(
          metadata.compression_mode);
    if (compression == rosbag2_compression::CompressionMode::FILE) {
      staging.emplace();
      stage_file_compressed_bag(bag, staging->path(), std::move(metadata),
                                metadata_io);
      uri = staging->path().string();
    }
  }
  std::unique_ptr<rosbag2_cpp::reader_interfaces::BaseReaderInterface> backend;
  if (compression == rosbag2_compression::CompressionMode::NONE)
    backend = std::make_unique<rosbag2_cpp::readers::SequentialReader>();
  else
    backend =
        std::make_unique<rosbag2_compression::SequentialCompressionReader>();
  rosbag2_cpp::Reader reader(std::move(backend));
  reader.open(uri);
  rosbag2_storage::StorageFilter filter;
  using Read = void (*)(SceneBuilder &,
                        const rosbag2_storage::SerializedBagMessage &, int64_t);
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
    const auto name = builder.topic(binding.component);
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
  if (!readers.count(builder.topic("odometry")))
    throw std::invalid_argument("odometry topic missing from bag: " +
                                builder.topic("odometry"));
  reader.set_filter(filter);
  while (reader.has_next()) {
    auto message = reader.read_next();
    readers.at(message->topic_name)(builder, *message, clock_offset_ns);
  }
  builder.prepare_recording();
}
} // namespace t4scene::ros2::generation
