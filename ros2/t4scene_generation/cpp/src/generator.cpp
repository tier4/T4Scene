#include "config.hpp"
#include "observations.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <rclcpp/logging.hpp>
#include <t4_scene/scene.hpp>
#include <t4scene_generation/generator.hpp>
#include <tuple>
#include <unordered_map>
#include <uuid/uuid.h>
#include <type_traits>

namespace t4scene::ros2::generation {
namespace {
using Vec = Eigen::Vector3d;
struct Motion {
  Vec position;
  Eigen::Quaterniond rotation;
  Vec velocity, angular;
  // Covariance of the position in Scene axes; unset when the source gives none.
  std::optional<Eigen::Matrix3d> position_covariance{};
};
double blend(double a, double b, double t) {
  const double delta = b - a;
  // Opposite finite endpoints can have a difference outside the double range.
  return std::isfinite(delta) ? a + t * delta : (1 - t) * a + t * b;
}
Vec blend(const Vec &a, const Vec &b, double t) {
  return a.binaryExpr(b, [t](double x, double y) { return blend(x, y, t); });
}
Motion blend(const Motion &a, const Motion &b, double t) {
  Motion value{
      blend(a.position, b.position, t), a.rotation.slerp(t, b.rotation),
      blend(a.velocity, b.velocity, t), blend(a.angular, b.angular, t)};
  // A convex combination of two covariances is a covariance.
  if (a.position_covariance && b.position_covariance)
    value.position_covariance =
        (1 - t) * *a.position_covariance + t * *b.position_covariance;
  return value;
}
struct Accel {
  Vec vector;
  bool body;
};
template <class T> struct Sample {
  int64_t measured, received;
  T value;
};
template <class T> using Samples = std::vector<Sample<T>>;
uint64_t distance(int64_t a, int64_t b) {
  return uint64_t(std::max(a, b)) - uint64_t(std::min(a, b));
}
// Filter before resolving duplicate measurement times. A late correction can be
// visible to a later decision even when the earlier decision used its
// predecessor.
template <class T> using View = std::vector<const Sample<T> *>;
using TimeSpan = std::pair<int64_t, int64_t>;
struct RecordingIndex {
  bool sorted = false;
  uint64_t max_stamp_lead = 0;

  void observe(int64_t measured, int64_t received) {
    if (measured > received)
      max_stamp_lead = std::max(max_stamp_lead, distance(measured, received));
  }

  // Every sample received by the cutoff has a measurement at or before this
  // bound, including early receipts and out-of-order corrections.
  int64_t latest_measurement(int64_t cutoff) const {
    return static_cast<int64_t>(
        std::min<__int128>(__int128(cutoff) + max_stamp_lead,
                           std::numeric_limits<int64_t>::max()));
  }
};
template <class T> bool earlier(const Sample<T> &a, const Sample<T> &b) {
  return std::tie(a.measured, a.received) < std::tie(b.measured, b.received);
}
struct AnyEndpoint {
  template <class T>
  std::optional<int64_t> operator()(const Sample<T> &, bool) const {
    return {};
  }
};

template <class T, class SkipEndpoint = AnyEndpoint>
View<T> eligible(const Samples<T> &rows, bool monotonic, Visibility visibility,
                 int64_t anchor, std::optional<int64_t> received_through,
                 bool one_per_stamp = true, const RecordingIndex &index = {},
                 std::optional<TimeSpan> span = {},
                 SkipEndpoint skip_endpoint = {}) {
  const auto visible = [&](const auto &row) {
    return (!received_through || row.received <= *received_through) &&
           (visibility == Visibility::All ||
            (row.measured <= anchor &&
             (visibility != Visibility::AtAnchor || row.received <= anchor)));
  };
  const auto before = [](const auto &row, int64_t t) { return row.measured < t; };
  const auto after = [](int64_t t, const auto &row) { return t < row.measured; };
  auto stop = rows.end();
  if (index.sorted && (visibility != Visibility::All || received_through)) {
    auto latest = visibility == Visibility::All
                      ? std::numeric_limits<int64_t>::max()
                      : anchor;
    if (received_through)
      latest = std::min(latest, index.latest_measurement(*received_through));
    stop = std::upper_bound(rows.begin(), stop, latest, after);
  }
  auto first = rows.begin(), last = stop;
  if (index.sorted && span) {
    first = std::lower_bound(first, last, span->first, before);
    last = std::upper_bound(first, last, span->second, after);
  }
  View<T> selected;
  selected.reserve(
      std::min(rows.size(), static_cast<size_t>(last - first) + 2));
  const auto append_visible = [&](auto begin, auto end) {
    for (auto it = begin; it != end; ++it)
      if (visible(*it))
        selected.push_back(&*it);
  };
  // Search outward from the requested span, testing the latest visible receipt at each stamp.
  // A skipped interval contains no usable endpoints, including its bounds.
  for (auto i = first; i != rows.begin();) {
    if (!visible(*--i))
      continue;
    const auto skip = skip_endpoint(*i, false);
    if (!skip) {
      append_visible(std::lower_bound(rows.begin(), i, i->measured, before),
                     std::next(i));
      break;
    }
    i = std::lower_bound(rows.begin(), i, *skip, before);
  }
  append_visible(first, last);
  for (auto i = last; i != stop;) {
    if (!visible(*i)) {
      ++i;
      continue;
    }
    const auto stamp_end = std::upper_bound(i, stop, i->measured, after);
    const auto winner = std::find_if(std::make_reverse_iterator(stamp_end),
                                     std::make_reverse_iterator(i), visible);
    const auto skip = skip_endpoint(*winner, true);
    if (!skip) {
      append_visible(i, stamp_end);
      break;
    }
    i = std::upper_bound(stamp_end, stop, *skip, after);
  }
  if (!monotonic) {
    if (!index.sorted)
      std::stable_sort(
          selected.begin(), selected.end(),
          [](const auto *a, const auto *b) { return earlier(*a, *b); });
    if (!one_per_stamp)
      return selected;
    // Keep the last eligible arrival at each duplicate stamp.
    auto end = std::unique(selected.rbegin(), selected.rend(),
                           [](const auto *a, const auto *b) {
                             return a->measured == b->measured;
                           });
    selected.erase(selected.begin(), end.base());
  }
  return selected;
}
int64_t latest_tolerated_stamp(int64_t time, const Rule &rule) {
  const auto tolerance =
      std::min(rule.tolerance_ns, rule.limit_ns.value_or(rule.tolerance_ns));
  return std::min(time, std::numeric_limits<int64_t>::max() - tolerance) +
         tolerance;
}
TimeSpan support_span(int64_t first, int64_t last, const Rule &rule) {
  if (rule.method == Method::Previous || rule.method == Method::PreviousPerGroup)
    last = latest_tolerated_stamp(last, rule);
  if (rule.method == Method::PreviousPerGroup) {
    const auto earliest = std::numeric_limits<int64_t>::min();
    first = rule.limit_ns
                ? std::max(first, earliest + *rule.limit_ns) - *rule.limit_ns
                : earliest;
  }
  return {first, last};
}
template <class T>
std::optional<Sample<T>> select(const View<T> &rows, int64_t time,
                                const Rule &rule) {
  if (rule.method == Method::Previous && rule.tolerance_ns) {
    auto end = std::upper_bound(
        rows.begin(), rows.end(), latest_tolerated_stamp(time, rule),
        [](int64_t t, const auto &s) { return t < s->measured; });
    if (end == rows.begin())
      return {};
    const auto *candidate = *std::prev(end);
    if (rule.limit_ns &&
        distance(candidate->measured, time) > uint64_t(*rule.limit_ns))
      return {};
    return *candidate;
  }
  auto it = std::lower_bound(
      rows.begin(), rows.end(), time,
      [](const auto &s, int64_t t) { return s->measured < t; });
  if (it != rows.end() && (*it)->measured == time)
    return **it;
  const auto *lo = it == rows.begin() ? nullptr : *std::prev(it);
  const auto *hi = it == rows.end() ? nullptr : *it;
  auto within = [&](const Sample<T> *s) {
    return s && (!rule.limit_ns ||
                 distance(s->measured, time) <= uint64_t(*rule.limit_ns));
  };
  if (rule.method == Method::Interpolate ||
      rule.method == Method::InterpolateOrHold ||
      rule.method == Method::InterpolateOrHoldPrevious) {
    if (lo && hi) {
      const auto gap = distance(hi->measured, lo->measured);
      if (!within(lo) || !within(hi) ||
          (rule.gap_ns && gap > uint64_t(*rule.gap_ns)))
        return {};
      const double weight = double(distance(time, lo->measured)) / double(gap);
      if constexpr (std::is_same_v<T, Motion> || std::is_same_v<T, Vec> ||
                    std::is_same_v<T, double>)
        return Sample<T>{time, std::max(lo->received, hi->received),
                         blend(lo->value, hi->value, weight)};
      else
        throw std::logic_error("cannot interpolate discrete messages");
    }
    if (rule.method == Method::Interpolate)
      return {};
  }
  const auto *chosen = lo;
  if (rule.method != Method::Previous &&
      rule.method != Method::InterpolateOrHoldPrevious && hi &&
      (!lo || distance(hi->measured, time) < distance(lo->measured, time)))
    chosen = hi;
  return within(chosen) ? std::optional<Sample<T>>(*chosen) : std::nullopt;
}
template <class T>
void mask_row(Array<T> &array, const std::vector<uint8_t> &missing,
              size_t width) {
  if (std::find(missing.begin(), missing.end(), 1) == missing.end())
    return;
  std::vector<uint8_t> mask(array.size());
  for (size_t i = 0; i < missing.size(); ++i)
    std::fill_n(mask.begin() + i * width, width, missing[i]);
  array.set_mask(std::move(mask));
}
int64_t grid_time(int64_t origin, int64_t offset, int64_t step) {
  const __int128 n = __int128(origin) + __int128(offset) * step;
  if (n < std::numeric_limits<int64_t>::min() ||
      n > std::numeric_limits<int64_t>::max())
    throw std::overflow_error("Scene grid exceeds int64 nanoseconds");
  return int64_t(n);
}
struct Grid {
  int64_t first, step;
  size_t count, current;
};
Grid window_grid(const Config &c, int64_t anchor) {
  if (!c.window)
    throw std::invalid_argument("build_window requires a window profile");
  const int64_t step = c.interval_ns, history = c.history_steps,
                future = c.future_steps;
  grid_time(anchor, future, step);
  return {grid_time(anchor, -history, step), step, size_t(history + 1 + future),
          size_t(history)};
}
// The position block of a row-major 6x6 pose covariance, in the parent frame.
// Unknown when it is all zero (the usual way to publish "not estimated") or
// fails the SDK's rule for a stored covariance (scene_detail::covariance_fault),
// so that every covariance taken here can be exported: the pose of a message
// with an unusable covariance is still a pose.
std::optional<Eigen::Matrix3d>
read_position_covariance(const std::array<double, 36> &pose_covariance) {
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      c(i, j) = pose_covariance[6 * i + j];
  if (c.isZero(0) || scene_detail::covariance_fault(c.data()))
    return std::nullopt;
  return Eigen::Matrix3d(0.5 * (c + c.transpose())); // its symmetric part
}
Motion read_motion(const nav_msgs::msg::Odometry &msg, const Config &config) {
  if (frame_name(msg.header.frame_id) != config.scene_frame ||
      frame_name(msg.child_frame_id) != config.body_frame)
    throw std::invalid_argument(
        "odometry parent or child frame differs from configured frames");
  const auto &p = msg.pose.pose;
  Eigen::Quaterniond q(p.orientation.w, p.orientation.x, p.orientation.y,
                       p.orientation.z);
  if (!q.coeffs().allFinite() || std::abs(q.norm() - 1) > 1e-3)
    throw std::invalid_argument("invalid odometry quaternion");
  q.normalize();
  auto vec = [](const auto &v) -> Vec { return {v.x, v.y, v.z}; };
  const auto &twist = msg.twist.twist;
  Motion value{vec(p.position), q, q * vec(twist.linear),
               q * vec(twist.angular)};
  if (!value.position.allFinite() || !value.velocity.allFinite() ||
      !value.angular.allFinite())
    throw std::invalid_argument("invalid odometry pose or twist");
  value.position_covariance = read_position_covariance(msg.pose.covariance);
  return value;
}
void write_motion(Array<double> &poses, Array<double> &vel, Array<double> &ang,
                  size_t i, const Motion &value) {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = value.rotation.toRotationMatrix();
  pose.translation() = value.position;
  for (size_t j = 0; j < 16; ++j)
    poses.set(i * 16 + j, pose.matrix()(j / 4, j % 4));
  for (size_t j = 0; j < 3; ++j) {
    vel.set(i * 3 + j, value.velocity[j]);
    ang.set(i * 3 + j, value.angular[j]);
  }
}
void write_covariance(Array<double> &covariances, size_t i,
                      const Eigen::Matrix3d &value) {
  for (size_t j = 0; j < 9; ++j)
    covariances.set(i * 9 + j, value(j / 3, j % 3));
}
SceneMetadata assign_scene_id(SceneMetadata meta) {
  if (meta.scene_id.empty()) {
    uuid_t uuid;
    uuid_generate_random(uuid);
    char text[37];
    uuid_unparse_lower(uuid, text);
    meta.scene_id = text;
  }
  return meta;
}
T4Scene observation(int64_t measured, SceneMetadata meta) {
  T4Scene result;
  result.scene_metadata = assign_scene_id(std::move(meta));
  result.timestamps_ns = Array<int64_t>::from_values({measured}, {1});
  return result;
}
Accel read_acceleration(const geometry_msgs::msg::AccelWithCovarianceStamped &m,
                        const Config &c) {
  bool body;
  if (c.acceleration_options.axes) {
    body = *c.acceleration_options.axes == AccelerationFrame::Body;
  } else {
    const auto frame = frame_name(m.header.frame_id);
    body = frame == c.body_frame;
    if (!body && frame != c.scene_frame)
      throw std::invalid_argument(
          "acceleration needs the configured Scene or body frame");
  }
  const auto &v = m.accel.accel.linear;
  Accel a{{v.x, v.y, v.z}, body};
  if (!a.vector.allFinite())
    throw std::invalid_argument("invalid acceleration");
  return a;
}
template <class MotionAt>
Samples<Vec> rotate_accelerations(const View<Accel> &input,
                                  const MotionAt &motion_at, int64_t first,
                                  int64_t last) {
  const auto begin = std::lower_bound(
      input.begin(), input.end(), first,
      [](const auto *sample, int64_t t) { return sample->measured < t; });
  const auto end = std::upper_bound(
      begin, input.end(), last,
      [](int64_t t, const auto *sample) { return t < sample->measured; });
  Samples<Vec> output;
  output.reserve(static_cast<size_t>(end - begin) + 2);
  const auto append = [&](const Sample<Accel> &sample) {
    Vec value = sample.value.vector;
    if (sample.value.body) {
      auto odom = motion_at(sample.measured);
      if (!odom)
        return false;
      value = odom->value.rotation * value;
    }
    output.push_back({sample.measured, sample.received, value});
    return true;
  };
  // Selection can distinguish a missing interpolation endpoint from a distant
  // one. Keep the nearest usable sample on either side of the requested grid.
  for (auto it = begin; it != input.begin();)
    if (append(**--it))
      break;
  for (auto it = begin; it != end; ++it)
    append(**it);
  for (auto it = end; it != input.end(); ++it)
    if (append(**it))
      break;
  return output;
}
struct ReceiptCutoffs {
  std::optional<int64_t> inputs, future;

  bool separate_future(Visibility visibility, size_t current,
                       size_t count) const {
    return current + 1 < count &&
           (visibility != Visibility::All || inputs != future);
  }
};
template <class Msg, class Project>
auto select_rows(const T4Scene &scene,
            const Samples<std::shared_ptr<const Msg>> &rows, const Input &input,
            const Config &config, int64_t anchor, const ReceiptCutoffs &cutoffs,
            Project project, bool measurement_order, const RecordingIndex &index) {
  // Receipt-ordered route samples use their receipt time as the selection key.
  const bool by_receipt = input.rule.method == Method::LatestReceived;
  const auto visibility = by_receipt ? Visibility::All : config.visibility;
  const bool monotonic = measurement_order && !by_receipt && config.monotonic;
  const bool split =
      cutoffs.separate_future(visibility, scene.current_index, scene.size());
  const auto rule = by_receipt ? Rule{Method::Previous, {}, {}} : input.rule;
  std::optional<int64_t> current_receipt_cutoff;
  if (by_receipt && config.window &&
      config.visibility == Visibility::DecisionSnapshot)
    current_receipt_cutoff = cutoffs.inputs;
  const auto first = scene.timestamps_ns.at(0);
  const auto last = scene.timestamps_ns.at(scene.size() - 1);
  const auto input_end = split ? anchor : last;
  const auto past = eligible(
      rows, monotonic, visibility, anchor, cutoffs.inputs, true, index,
      support_span(std::min(first, current_receipt_cutoff.value_or(first)),
                   std::max(input_end, current_receipt_cutoff.value_or(input_end)),
                   rule));
  const auto future =
      split ? eligible(rows, monotonic, Visibility::All, anchor, cutoffs.future,
                       true, index,
                       support_span(scene.timestamps_ns.at(scene.current_index + 1), last, rule))
            : View<std::shared_ptr<const Msg>>{};
  std::vector<decltype(project(rows.front().value))> selected;
  selected.reserve(scene.size());
  for (size_t i = 0; i < scene.size(); ++i) {
    const auto cutoff = i == scene.current_index && current_receipt_cutoff
                            ? *current_receipt_cutoff
                            : scene.timestamps_ns.at(i);
    const auto sample =
        select(split && i > scene.current_index ? future : past, cutoff, rule);
    selected.push_back(sample ? project(sample->value) : nullptr);
  }
  return selected;
}
template <class Msg>
const Msg *
pack_selected(T4Scene &scene, const Samples<std::shared_ptr<const Msg>> &rows,
              const Input &input, const Config &config, int64_t anchor,
              const ReceiptCutoffs &cutoffs, bool measurement_order = true,
              const RecordingIndex &index = {}) {
  const auto selected = select_rows(scene, rows, input, config, anchor, cutoffs,
                                    [](const auto &row) { return row.get(); },
                                    measurement_order, index);
  pack(scene, selected);
  return selected.at(scene.current_index);
}
using Lights = autoware_perception_msgs::msg::TrafficLightGroupArray;
// Advance through eligible observations once, keeping one message per group.
// The list orders groups by newest message first and keeps their order within
// a message, including repeated IDs in that same message.
void select_light_groups(
    const View<std::shared_ptr<const Lights>> &view, const T4Scene &scene,
    const Rule &rule, size_t first, size_t end,
    std::vector<SelectedLightRow> &selected) {
  using ActiveGroups = std::list<TimedLightGroup>;
  struct GroupUpdate {
    size_t message{};
    std::vector<ActiveGroups::iterator> occurrences;
  };
  ActiveGroups active;
  std::unordered_map<int64_t, GroupUpdate> by_id;
  const auto erase_update = [&](const GroupUpdate &update) {
    for (auto entry : update.occurrences)
      active.erase(entry);
  };

  size_t next = 0;
  for (size_t i = first; i < end; ++i) {
    const auto time = scene.timestamps_ns.at(i);
    const auto latest = latest_tolerated_stamp(time, rule);
    while (next < view.size() && view[next]->measured <= latest) {
      const auto &sample = *view[next];
      const auto &groups = sample.value->traffic_light_groups;
      for (auto group = groups.rbegin(); group != groups.rend(); ++group) {
        auto &update = by_id[group->traffic_light_group_id];
        if (update.message != next) {
          erase_update(update);
          update.occurrences.clear();
          update.message = next;
        }
        active.push_front({&*group, sample.measured});
        update.occurrences.push_back(active.begin());
      }
      ++next;
    }
    if (rule.limit_ns) {
      while (!active.empty() &&
             distance(active.back().timestamp_ns, time) > uint64_t(*rule.limit_ns)) {
        auto update = by_id.find(active.back().group->traffic_light_group_id);
        erase_update(update->second);
        by_id.erase(update);
      }
    }
    auto &row = selected[i];
    if (next && (!rule.limit_ns ||
                 distance(view[next - 1]->measured, time) <= uint64_t(*rule.limit_ns)))
      row.newest = view[next - 1]->value.get();
    row.groups.assign(active.begin(), active.end());
  }
}

void pack_lights(T4Scene &scene,
                 const Samples<std::shared_ptr<const Lights>> &rows,
                 const Input &input, const Config &config, int64_t anchor,
                 const ReceiptCutoffs &cutoffs, const RecordingIndex &index) {
  if (input.rule.method != Method::PreviousPerGroup) {
    pack_selected(scene, rows, input, config, anchor, cutoffs, false, index);
    return;
  }
  const bool split = cutoffs.separate_future(config.visibility,
                                             scene.current_index, scene.size());
  const auto last = scene.timestamps_ns.at(scene.size() - 1);
  const auto past = eligible(
      rows, false, config.visibility, anchor, cutoffs.inputs, false, index,
      support_span(scene.timestamps_ns.at(0), split ? anchor : last, input.rule));
  const auto future =
      split ? eligible(rows, false, Visibility::All, anchor, cutoffs.future,
                       false, index,
                       support_span(scene.timestamps_ns.at(scene.current_index + 1),
                                    last, input.rule))
            : View<std::shared_ptr<const Lights>>{};
  std::vector<SelectedLightRow> selected(scene.size());
  const size_t input_end = split ? scene.current_index + 1 : scene.size();
  select_light_groups(past, scene, input.rule, 0, input_end, selected);
  if (split)
    select_light_groups(future, scene, input.rule, input_end, scene.size(), selected);
  pack(scene, selected);
}
} // namespace
struct SceneBuilder::Impl {
  Config config;
  const BoxExpansion box_expansion;
  mutable std::mutex mutex;
  Samples<Motion> motion;
  Samples<double> steering;
  Samples<
      std::shared_ptr<const autoware_vehicle_msgs::msg::TurnIndicatorsReport>>
      indicator;
  Samples<std::shared_ptr<const BufferedTracks>> annotations;
  Samples<std::shared_ptr<
      const autoware_perception_msgs::msg::TrafficLightGroupArray>>
      traffic_lights;
  Samples<std::shared_ptr<const RouteObservation>> route;
  Samples<Accel> acceleration;
  RecordingIndex recording_index;
  std::optional<int64_t> discarded_before;
  std::optional<std::chrono::steady_clock::time_point> last_odometry_warning;

  bool route_uses_receipt_time() const {
    const auto input = config.additional.find("route");
    return input != config.additional.end() &&
           input->second.rule.method == Method::LatestReceived;
  }

  bool route_is_persistent() const {
    const auto input = config.additional.find("route");
    return input != config.additional.end() &&
           input->second.rule.method == Method::Previous &&
           !input->second.rule.limit_ns;
  }

  // The caller holds mutex. A late arrival can be out of measurement order.
  std::optional<TrackPosition> previous_track_position(const std::string &id,
                                                       int64_t measured,
                                                       int64_t received) const {
    const auto limit = config.additional.at("annotations").rule.limit_ns;
    auto it = std::lower_bound(
        annotations.begin(), annotations.end(), measured,
        [](const auto &row, int64_t time) { return row.measured < time; });
    std::optional<int64_t> selected_stamp;
    while (it != annotations.begin()) {
      --it;
      if (limit && distance(it->measured, measured) > uint64_t(*limit))
        break;
      if (it->received > received || selected_stamp == it->measured)
        continue;
      selected_stamp = it->measured;
      // In reverse receipt order, the first visible row is the latest correction.
      // Search older stamps if that correction omits the ID.
      if (auto position = it->value->raw_position(id))
        return position;
    }
    return std::nullopt;
  }

  template <class T, class Read>
  bool admit(Samples<T> &rows, const std::string &topic, int64_t received,
             Read read, bool allow_before_cutoff = false,
             bool measurement_order = true) {
    if (topic.empty())
      return false;
    try {
      std::unique_lock lock(mutex, std::defer_lock);
      auto [measured, value] = [&] {
        if constexpr (std::is_invocable_v<Read, decltype(lock) &>)
          return read(lock);
        else
          return read();
      }();
      if (!lock.owns_lock())
        lock.lock();
      const bool before_cutoff = !allow_before_cutoff && discarded_before &&
                                 measured < *discarded_before;
      const bool non_increasing = measurement_order && config.monotonic &&
                                  !rows.empty() &&
                                  measured <= rows.back().measured;
      if (!before_cutoff && !non_increasing) {
        Sample<T> sample{measured, received, std::move(value)};
        // Track resolution needs ordered snapshots during ingestion. A builder
        // returned by open_bag also keeps its prepared order on later arrivals.
        const bool ordered =
            recording_index.sorted ||
            std::is_same_v<T, std::shared_ptr<const BufferedTracks>>;
        if (ordered && !rows.empty() && earlier(sample, rows.back())) {
          const auto pos =
              std::upper_bound(rows.begin(), rows.end(), sample, earlier<T>);
          rows.insert(pos, std::move(sample));
        } else {
          rows.push_back(std::move(sample));
        }
        recording_index.observe(measured, received);
        return true;
      }
      if (config.monotonic && topic == config.odometry.topic) {
        const auto now = std::chrono::steady_clock::now();
        if (!last_odometry_warning ||
            now - *last_odometry_warning >= std::chrono::seconds(5)) {
          last_odometry_warning = now;
          const auto boundary =
              before_cutoff ? *discarded_before : rows.back().measured;
          lock.unlock();
          RCLCPP_WARN(
              rclcpp::get_logger("t4scene_generation"),
              "Rejected odometry on %s: measurement stamp %lld ns %s %lld ns. "
              "Call reset() if the reference clock restarted.",
              topic.c_str(), static_cast<long long>(measured),
              before_cutoff ? "precedes discard cutoff" : "did not advance past",
              static_cast<long long>(boundary));
        }
      }
      return false;
    } catch (const std::invalid_argument &error) {
      RCLCPP_WARN(rclcpp::get_logger("t4scene_generation"),
                  "Rejected observation on %s received at %lld ns: %s",
                  topic.c_str(), static_cast<long long>(received),
                  error.what());
      return false;
    }
  }

  Impl(Config c, BoxExpansion expansion)
      : config(std::move(c)), box_expansion(std::move(expansion)) {
    validate_box_expansion(box_expansion);
  }
  T4Scene range(std::optional<int64_t> start, std::optional<int64_t> end,
                SceneMetadata meta, bool include_annotations,
                PerceptionOutputs *outputs) const {
    if (config.window)
      throw std::invalid_argument("range generation requires a range profile");
    std::optional<int64_t> first, last;
    if (recording_index.sorted || config.monotonic) {
      const auto before = [](const auto &row, int64_t t) {
        return row.measured < t;
      };
      const auto begin =
          start ? std::lower_bound(motion.begin(), motion.end(), *start, before)
                : motion.begin();
      if (begin != motion.end() && (!end || begin->measured < *end)) {
        first = begin->measured;
        last = motion.back().measured;
      }
    } else {
      for (const auto &r : motion) {
        if ((start && r.measured < *start) || (end && r.measured >= *end))
          continue;
        if (!first || r.measured < *first)
          first = r.measured;
        if (!last || r.measured > *last)
          last = r.measured;
      }
    }
    if (!first)
      throw std::runtime_error("no reference odometry in requested range");
    const auto step = config.interval_ns;
    const auto steps =
        distance(end ? *end - 1 : *last, *first) / uint64_t(step);
    if (steps >= uint64_t(std::numeric_limits<int64_t>::max()))
      throw std::length_error("range too large");
    return build({*first, step, size_t(steps + 1), 0}, std::move(meta), {},
                 nullptr, include_annotations, outputs);
  }
  int64_t acceleration_gap_edge(int64_t t, bool forward) const {
    const auto limit = config.odometry.rule.limit_ns;
    if (!limit || config.acceleration_options.axes != AccelerationFrame::Body)
      return t;
    // With fixed body axes, stamps farther than the delta limit from both
    // bordering odometry measurements cannot supply an acceleration endpoint.
    const auto next = std::lower_bound(
        motion.begin(), motion.end(), t,
        [](const auto &row, int64_t time) { return row.measured < time; });
    if ((next != motion.end() &&
         distance(next->measured, t) <= uint64_t(*limit)) ||
        (next != motion.begin() &&
         distance(std::prev(next)->measured, t) <= uint64_t(*limit)))
      return t;
    if (forward)
      return next == motion.end() ? std::numeric_limits<int64_t>::max()
                                  : next->measured - *limit - 1;
    return next == motion.begin() ? std::numeric_limits<int64_t>::min()
                                  : std::prev(next)->measured + *limit + 1;
  }
  T4Scene build(Grid grid, SceneMetadata metadata, ReceiptCutoffs cutoffs = {},
                autoware_planning_msgs::msg::LaneletRoute::ConstSharedPtr
                    *active_route = nullptr,
                bool include_annotations = true,
                PerceptionOutputs *outputs = nullptr) const {
    T4Scene scene;
    scene.scene_metadata = assign_scene_id(std::move(metadata));
    PerceptionOutputs batch{{scene.scene_metadata.scene_id}};
    const auto n = grid.count;
    const auto anchor = grid_time(grid.first, grid.current, grid.step);
    const auto visibility = config.visibility;
    const bool separate_future =
        cutoffs.separate_future(visibility, grid.current, n);
    const auto last = grid_time(grid.first, n - 1, grid.step);
    const auto past_end = separate_future ? anchor : last;
    const auto future_first =
        separate_future ? grid_time(grid.first, grid.current + 1, grid.step) : last;
    const auto past_motion = eligible(
        motion, config.monotonic, visibility, anchor, cutoffs.inputs, true,
        recording_index, support_span(grid.first, past_end, config.odometry.rule));
    const auto future_motion =
        separate_future
            ? eligible(motion, config.monotonic, Visibility::All, anchor,
                       cutoffs.future, true, recording_index,
                       support_span(future_first, last, config.odometry.rule))
            : View<Motion>{};
    const auto past_steer =
        config.steering
            ? eligible(steering, config.monotonic, visibility, anchor,
                       cutoffs.inputs, true, recording_index,
                       support_span(grid.first, past_end, config.steering->rule))
            : View<double>{};
    const auto future_steer =
        config.steering && separate_future
            ? eligible(steering, config.monotonic, Visibility::All, anchor,
                       cutoffs.future, true, recording_index,
                       support_span(future_first, last, config.steering->rule))
            : View<double>{};
    scene.current_index = grid.current;
    scene.timestamps_ns = Array<int64_t>({n});
    auto &ego = scene.ego.emplace();
    auto &poses = ego.poses_3d.emplace(std::vector<uint64_t>{n, 4, 4});
    auto &vel = ego.velocities_3d.emplace(std::vector<uint64_t>{n, 3});
    auto &ang = ego.angular_velocities_3d.emplace(std::vector<uint64_t>{n, 3});
    auto &odom_time =
        ego.odometry_timestamps_ns.emplace(std::vector<uint64_t>{n});
    std::vector<uint8_t> missing_motion(n, 1), missing_steer(n, 1);
    Array<double> covariance(std::vector<uint64_t>{n, 3, 3});
    std::vector<uint8_t> missing_covariance(n, 1);
    if (config.steering) {
      ego.tire_steering_angles.emplace(std::vector<uint64_t>{n});
      ego.tire_steering_timestamps_ns.emplace(std::vector<uint64_t>{n});
    }
    for (size_t i = 0; i < n; ++i) {
      const auto time = grid_time(grid.first, i, grid.step);
      scene.timestamps_ns.set(i, time);
      const bool future = separate_future && i > grid.current;
      if (auto s = select(future ? future_motion : past_motion, time,
                          config.odometry.rule)) {
        missing_motion[i] = 0;
        odom_time.set(i, s->measured);
        write_motion(poses, vel, ang, i, s->value);
        if (const auto &c = s->value.position_covariance) {
          missing_covariance[i] = 0;
          write_covariance(covariance, i, *c);
        }
      }
      if (config.steering) {
        if (auto s = select(future ? future_steer : past_steer, time,
                            config.steering->rule)) {
          missing_steer[i] = 0;
          ego.tire_steering_angles->set(i, s->value);
          ego.tire_steering_timestamps_ns->set(i, s->measured);
        }
      }
    }
    auto &available = ego.available.emplace(std::vector<uint64_t>{n});
    for (size_t i = 0; i < n; ++i)
      available.set(i, !missing_motion[i] || !missing_steer[i]);
    mask_row(poses, missing_motion, 16);
    mask_row(vel, missing_motion, 3);
    mask_row(ang, missing_motion, 3);
    mask_row(odom_time, missing_motion, 1);
    // A source that never reports a covariance leaves the column out.
    if (std::find(missing_covariance.begin(), missing_covariance.end(), 0) !=
        missing_covariance.end()) {
      mask_row(covariance, missing_covariance, 9);
      ego.position_covariances_3d = std::move(covariance);
    }
    if (config.steering) {
      mask_row(*ego.tire_steering_angles, missing_steer, 1);
      mask_row(*ego.tire_steering_timestamps_ns, missing_steer, 1);
    }
    if (auto it = config.additional.find("indicator");
        it != config.additional.end())
      pack_selected(scene, indicator, it->second, config, anchor, cutoffs,
                    true, recording_index);
    if (auto it = config.additional.find("annotations");
        it != config.additional.end() && (include_annotations || outputs)) {
      const auto tracks = select_rows(
          scene, annotations, it->second, config, anchor, cutoffs,
          [](const auto &row) { return &row->output; }, true, recording_index);
      pack_tracks(scene, tracks, include_annotations, config.window,
                  outputs ? &batch : nullptr);
    }
    if (auto it = config.additional.find("traffic_lights");
        it != config.additional.end())
      pack_lights(scene, traffic_lights, it->second, config, anchor, cutoffs,
                  recording_index);
    if (auto it = config.additional.find("route");
        it != config.additional.end()) {
      const auto *selected =
          pack_selected(scene, route, it->second, config, anchor, cutoffs,
                        true, recording_index);
      if (active_route && selected)
        *active_route = selected->source;
    }
    if (auto it = config.additional.find("acceleration");
        it != config.additional.end()) {
      auto aligned = [&](Visibility visibility, const View<Motion> &odometry,
                         std::optional<int64_t> through, int64_t first,
                         int64_t last) {
        const auto motion_at = [&](int64_t time) {
          if (!recording_index.sorted || (first <= time && time <= last))
            return select(odometry, time, config.odometry.rule);
          // Body-acceleration selection can need an odometry endpoint outside
          // the Scene grid. Look it up against the same receipt cutoff.
          const auto support = eligible(
              motion, config.monotonic, visibility, anchor, through, true,
              recording_index, support_span(time, time, config.odometry.rule));
          return select(support, time, config.odometry.rule);
        };
        const auto span = support_span(first, last, it->second.rule);
        const auto skip_endpoint = [&](const Sample<Accel> &sample,
                                       bool forward) -> std::optional<int64_t> {
          const auto t = sample.measured;
          if (!sample.value.body || motion_at(t))
            return {};
          return acceleration_gap_edge(t, forward);
        };
        const auto samples =
            eligible(acceleration, config.monotonic, visibility, anchor,
                     through, true, recording_index, span, skip_endpoint);
        return rotate_accelerations(samples, motion_at, span.first, span.second);
      };
      auto past = aligned(visibility, past_motion, cutoffs.inputs, grid.first, past_end);
      auto future =
          separate_future ? aligned(Visibility::All, future_motion, cutoffs.future,
                                    future_first, last)
                          : Samples<Vec>{};
      auto past_view = eligible(past, true, Visibility::All, anchor, {});
      auto future_view = eligible(future, true, Visibility::All, anchor, {});
      auto &acc = ego.accelerations_3d.emplace(std::vector<uint64_t>{n, 3});
      auto &stamps =
          ego.acceleration_timestamps_ns.emplace(std::vector<uint64_t>{n});
      std::vector<uint8_t> missing(n, 1);
      for (size_t i = 0; i < n; ++i) {
        auto value = select(separate_future && i > grid.current ? future_view
                                                                : past_view,
                            scene.timestamps_ns.at(i), it->second.rule);
        if (!value)
          continue;
        missing[i] = 0;
        available.set(i, true);
        stamps.set(i, value->measured);
        for (size_t j = 0; j < 3; ++j)
          acc.set(3 * i + j, value->value[j]);
      }
      mask_row(acc, missing, 3);
      mask_row(stamps, missing, 1);
    }
    if (config.validate_scene)
      scene.validate();
    if (outputs) {
      if (config.validate_scene)
        batch.validate();
      *outputs = std::move(batch);
    }
    return scene;
  }
};
SceneBuilder::SceneBuilder(const std::filesystem::path &config)
    : SceneBuilder(config, {}) {}
SceneBuilder::SceneBuilder(const std::filesystem::path &config,
                           BoxExpansion expansion)
    : SceneBuilder(
          std::make_unique<Impl>(load_config(config), std::move(expansion))) {}
SceneBuilder::SceneBuilder(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
std::unique_ptr<SceneBuilder> SceneBuilder::from_yaml(const std::string &yaml,
                                                      BoxExpansion expansion) {
  return std::unique_ptr<SceneBuilder>(new SceneBuilder(
      std::make_unique<Impl>(parse_config(yaml), std::move(expansion))));
}
SceneBuilder::~SceneBuilder() = default;

void SceneBuilder::prepare_recording() {
  const auto sort = [](auto &rows) {
    const auto cmp = [](const auto &a, const auto &b) { return earlier(a, b); };
    if (!std::is_sorted(rows.begin(), rows.end(), cmp))
      std::stable_sort(rows.begin(), rows.end(), cmp);
  };
  sort(impl_->motion);
  sort(impl_->steering);
  sort(impl_->indicator);
  sort(impl_->annotations);
  sort(impl_->traffic_lights);
  sort(impl_->route);
  sort(impl_->acceleration);
  impl_->recording_index.sorted = true;
}
bool SceneBuilder::ingest(const nav_msgs::msg::Odometry &msg,
                          int64_t received) {
  return impl_->admit(impl_->motion, impl_->config.odometry.topic, received,
                      [&] {
                        return std::pair{measurement_time(msg.header.stamp),
                                         read_motion(msg, impl_->config)};
                      });
}
bool SceneBuilder::ingest(const autoware_vehicle_msgs::msg::SteeringReport &msg,
                          int64_t received) {
  return impl_->admit(impl_->steering, topic("steering"), received, [&] {
    if (!std::isfinite(msg.steering_tire_angle))
      throw std::invalid_argument("invalid steering angle");
    return std::pair{measurement_time(msg.stamp),
                     double(msg.steering_tire_angle)};
  });
}
bool SceneBuilder::ingest(
    const autoware_vehicle_msgs::msg::TurnIndicatorsReport &msg,
    int64_t received) {
  return impl_->admit(impl_->indicator, topic("indicator"), received, [&] {
    if (msg.report > 3)
      throw std::invalid_argument("invalid turn indicator");
    return std::pair{
        measurement_time(msg.stamp),
        std::make_shared<
            const autoware_vehicle_msgs::msg::TurnIndicatorsReport>(msg)};
  });
}
T4Scene SceneBuilder::convert(
    const autoware_vehicle_msgs::msg::TurnIndicatorsReport &msg,
    SceneMetadata meta) const {
  if (msg.report > 3)
    throw std::invalid_argument("invalid turn indicator");
  auto scene = observation(measurement_time(msg.stamp), std::move(meta));
  scene.ego.emplace().available = Array<bool>::from_values({true}, {1});
  pack(scene,
       std::vector<const autoware_vehicle_msgs::msg::TurnIndicatorsReport *>{
           &msg});
  scene.validate();
  return scene;
}
bool SceneBuilder::ingest(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    int64_t received) {
  return impl_->admit(
      impl_->annotations, topic("annotations"), received, [&](auto &lock) {
        if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
          throw std::invalid_argument("unexpected annotations frame");
        const auto stamp = measurement_time(msg.header.stamp);
        BufferedTracks objects;
        objects.output = read_perception(
            msg, impl_->box_expansion,
            [&](const std::string &id) {
              if (!lock.owns_lock())
                lock.lock();
              return impl_->previous_track_position(id, stamp, received);
            },
            &objects.raw_box_positions);
        return std::pair{stamp, std::make_shared<const BufferedTracks>(
                                    std::move(objects))};
      });
}
T4Scene SceneBuilder::convert_impl(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    SceneMetadata meta, bool include_annotations,
    PerceptionOutputs *outputs) const {
  if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
    throw std::invalid_argument("unexpected annotations frame");
  auto objects = read_perception(msg, impl_->box_expansion);
  auto scene = observation(objects.timestamp_ns, std::move(meta));
  PerceptionOutputs batch{{scene.scene_metadata.scene_id}};
  pack_tracks(scene, {&objects}, include_annotations, true,
              outputs ? &batch : nullptr);
  scene.validate();
  if (outputs) {
    batch.validate();
    *outputs = std::move(batch);
  }
  return scene;
}
bool SceneBuilder::ingest(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg,
    int64_t received) {
  // Several recognizers can publish interleaved updates for different groups.
  // Keep every message, including updates with the same measurement stamp.
  return impl_->admit(
      impl_->traffic_lights, topic("traffic_lights"), received,
      [&] {
        check_observation(msg);
        return std::pair{
            measurement_time(msg.stamp),
            std::make_shared<
                const autoware_perception_msgs::msg::TrafficLightGroupArray>(
                msg)};
      },
      false, false);
}
T4Scene SceneBuilder::convert(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg,
    SceneMetadata meta) const {
  check_observation(msg);
  auto scene = observation(measurement_time(msg.stamp), std::move(meta));

  pack(
      scene,
      std::vector<
          const autoware_perception_msgs::msg::TrafficLightGroupArray *>{&msg});
  scene.validate();
  return scene;
}
bool SceneBuilder::ingest(const autoware_planning_msgs::msg::LaneletRoute &msg,
                          int64_t received) {
  const bool use_receipt_time = impl_->route_uses_receipt_time();
  auto read = [&] {
    if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
      throw std::invalid_argument("unexpected route frame");
    auto route = read_route(msg);
    route.source =
        std::make_shared<const autoware_planning_msgs::msg::LaneletRoute>(msg);
    const auto time = use_receipt_time ? received : *route.route.timestamp_ns;
    return std::pair{
        time, std::make_shared<const RouteObservation>(std::move(route))};
  };
  return impl_->admit(impl_->route, topic("route"), received, read,
                      use_receipt_time || impl_->route_is_persistent(),
                      !use_receipt_time);
}
T4Scene
SceneBuilder::convert(const autoware_planning_msgs::msg::LaneletRoute &msg,
                      SceneMetadata meta) const {
  if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
    throw std::invalid_argument("unexpected route frame");
  const auto route = read_route(msg);
  auto scene = observation(*route.route.timestamp_ns, std::move(meta));
  pack(scene, std::vector<const RouteObservation *>{&route});
  return scene;
}
bool SceneBuilder::ingest(
    const geometry_msgs::msg::AccelWithCovarianceStamped &msg,
    int64_t received) {
  return impl_->admit(impl_->acceleration, topic("acceleration"), received,
                      [&] {
                        return std::pair{measurement_time(msg.header.stamp),
                                         read_acceleration(msg, impl_->config)};
                      });
}
T4Scene SceneBuilder::convert(const nav_msgs::msg::Odometry &msg,
                              SceneMetadata meta) const {
  auto time = measurement_time(msg.header.stamp);
  auto scene = observation(time, std::move(meta));
  auto &ego = scene.ego.emplace();
  auto &p = ego.poses_3d.emplace(std::vector<uint64_t>{1, 4, 4});
  auto &v = ego.velocities_3d.emplace(std::vector<uint64_t>{1, 3});
  auto &w = ego.angular_velocities_3d.emplace(std::vector<uint64_t>{1, 3});
  const auto motion = read_motion(msg, impl_->config);
  write_motion(p, v, w, 0, motion);
  if (motion.position_covariance)
    write_covariance(
        ego.position_covariances_3d.emplace(std::vector<uint64_t>{1, 3, 3}), 0,
        *motion.position_covariance);
  ego.odometry_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene
SceneBuilder::convert(const autoware_vehicle_msgs::msg::SteeringReport &msg,
                      SceneMetadata meta) const {
  if (!std::isfinite(msg.steering_tire_angle))
    throw std::invalid_argument("invalid steering angle");
  auto scene = observation(measurement_time(msg.stamp), std::move(meta));
  auto &ego = scene.ego.emplace();
  ego.tire_steering_angles =
      Array<double>::from_values({msg.steering_tire_angle}, {1});
  ego.tire_steering_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene
SceneBuilder::convert(const geometry_msgs::msg::AccelWithCovarianceStamped &msg,
                      SceneMetadata meta) const {
  const auto time = measurement_time(msg.header.stamp);
  auto accel = read_acceleration(msg, impl_->config);
  if (accel.body) {
    std::lock_guard lock(impl_->mutex);
    const auto support = eligible(
        impl_->motion, impl_->config.monotonic, impl_->config.visibility, time,
        {}, true, impl_->recording_index,
        support_span(time, time, impl_->config.odometry.rule));
    auto orientation = select(support, time, impl_->config.odometry.rule);
    if (!orientation)
      throw std::invalid_argument(
          "body acceleration needs odometry at its measurement time");
    accel.vector = orientation->value.rotation * accel.vector;
  }
  auto scene = observation(time, std::move(meta));
  auto &ego = scene.ego.emplace();
  ego.accelerations_3d = Array<double>::from_values(
      {accel.vector.x(), accel.vector.y(), accel.vector.z()}, {1, 3});
  ego.acceleration_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene SceneBuilder::build_window_impl(int64_t anchor, SceneMetadata meta,
                                        std::optional<int64_t> received_through,
                                        bool include_annotations,
                                        PerceptionOutputs *outputs) const {
  std::lock_guard lock(impl_->mutex);
  return impl_->build(window_grid(impl_->config, anchor), std::move(meta),
                      {received_through, received_through}, nullptr,
                      include_annotations, outputs);
}
WindowWithRoute SceneBuilder::build_window_with_route_impl(
    int64_t anchor, SceneMetadata meta, std::optional<int64_t> received_through,
    bool include_annotations, PerceptionOutputs *outputs) const {
  std::lock_guard lock(impl_->mutex);
  WindowWithRoute window;
  window.scene =
      impl_->build(window_grid(impl_->config, anchor), std::move(meta),
                   {received_through, received_through}, &window.active_route,
                   include_annotations, outputs);
  return window;
}
T4Scene SceneBuilder::build_recorded_window_impl(
    int64_t anchor, SceneMetadata meta, std::optional<int64_t> received_through,
    bool include_annotations, PerceptionOutputs *outputs) const {
  return build_recorded_window_with_route_impl(
             anchor, std::move(meta), received_through,
             include_annotations, outputs)
      .scene;
}
WindowWithRoute SceneBuilder::build_recorded_window_with_route_impl(
    int64_t anchor, SceneMetadata meta, std::optional<int64_t> received_through,
    bool include_annotations, PerceptionOutputs *outputs) const {
  std::lock_guard lock(impl_->mutex);
  const auto grid = window_grid(impl_->config, anchor);
  if (!received_through) {
    const auto &motion = impl_->motion;
    if (impl_->config.monotonic) {
      const auto sample = std::lower_bound(
          motion.begin(), motion.end(), anchor,
          [](const auto &row, int64_t t) { return row.measured < t; });
      if (sample != motion.end() && sample->measured == anchor)
        received_through = sample->received;
    } else if (impl_->recording_index.sorted) {
      const auto end = std::upper_bound(
          motion.begin(), motion.end(), anchor,
          [](int64_t t, const auto &row) { return t < row.measured; });
      if (end != motion.begin() && std::prev(end)->measured == anchor)
        received_through = std::prev(end)->received;
    } else {
      for (const auto &sample : motion)
        if (sample.measured == anchor &&
            (!received_through || sample.received > *received_through))
          received_through = sample.received;
    }
    if (!received_through)
      throw std::invalid_argument("recorded window requires an odometry anchor");
  }
  WindowWithRoute window;
  window.scene =
      impl_->build(grid, std::move(meta), {received_through, std::nullopt},
                   &window.active_route, include_annotations, outputs);
  return window;
}
T4Scene
SceneBuilder::build_latest_window_impl(SceneMetadata meta,
                                       bool include_annotations,
                                       PerceptionOutputs *outputs) const {
  std::lock_guard lock(impl_->mutex);
  if (impl_->motion.empty())
    throw std::runtime_error("no odometry anchor");
  const auto &motion = impl_->motion;
  auto latest = motion.back().measured;
  if (!impl_->recording_index.sorted && !impl_->config.monotonic)
    latest = std::max_element(motion.begin(), motion.end(), [](const auto &a, const auto &b) {
      return a.measured < b.measured;
    })->measured;
  return impl_->build(window_grid(impl_->config, latest), std::move(meta), {},
                      nullptr, include_annotations, outputs);
}
T4Scene SceneBuilder::build_range_impl(SceneMetadata meta,
                                       std::optional<int64_t> start,
                                       std::optional<int64_t> end,
                                       bool include_annotations,
                                       PerceptionOutputs *outputs) const {
  std::lock_guard lock(impl_->mutex);
  if (start && end && *start >= *end)
    throw std::invalid_argument("build_range requires start < end");
  return impl_->range(start, end, std::move(meta), include_annotations,
                      outputs);
}
T4Scene
SceneBuilder::convert(const autoware_perception_msgs::msg::TrackedObjects &msg,
                      SceneMetadata meta,
                      bool include_annotations) const {
  return convert_impl(msg, std::move(meta), include_annotations,
                      nullptr);
}
SceneWithOutputs SceneBuilder::convert_with_outputs(
    const autoware_perception_msgs::msg::TrackedObjects &msg,
    SceneMetadata meta, bool include_annotations) const {
  SceneWithOutputs result;
  result.scene = convert_impl(msg, std::move(meta), include_annotations,
                              &result.outputs);
  return result;
}
T4Scene SceneBuilder::build_window(int64_t anchor, SceneMetadata meta,
                                   std::optional<int64_t> received_through,
                                   bool include_annotations) const {
  return build_window_impl(anchor, std::move(meta), received_through,
                           include_annotations, nullptr);
}
SceneWithOutputs
SceneBuilder::build_window_with_outputs(int64_t anchor, SceneMetadata meta,
                                        std::optional<int64_t> received_through,
                                        bool include_annotations) const {
  SceneWithOutputs result;
  result.scene = build_window_impl(anchor, std::move(meta), received_through,
                                   include_annotations, &result.outputs);
  return result;
}
WindowWithRoute
SceneBuilder::build_window_with_route(int64_t anchor, SceneMetadata meta,
                                      std::optional<int64_t> received_through,
                                      bool include_annotations) const {
  return build_window_with_route_impl(anchor, std::move(meta), received_through,
                                      include_annotations, nullptr);
}
T4Scene
SceneBuilder::build_recorded_window(int64_t anchor, SceneMetadata meta,
                                    std::optional<int64_t> received_through,
                                    bool include_annotations) const {
  return build_recorded_window_impl(anchor, std::move(meta), received_through,
                                    include_annotations, nullptr);
}
SceneWithOutputs SceneBuilder::build_recorded_window_with_outputs(
    int64_t anchor, SceneMetadata meta, std::optional<int64_t> received_through,
    bool include_annotations) const {
  SceneWithOutputs result;
  result.scene =
      build_recorded_window_impl(anchor, std::move(meta), received_through,
                                 include_annotations, &result.outputs);
  return result;
}
WindowWithRoute SceneBuilder::build_recorded_window_with_route(
    int64_t anchor, SceneMetadata meta, std::optional<int64_t> received_through,
    bool include_annotations) const {
  return build_recorded_window_with_route_impl(
      anchor, std::move(meta), received_through, include_annotations,
      nullptr);
}
T4Scene
SceneBuilder::build_latest_window(SceneMetadata meta,
                                  bool include_annotations) const {
  return build_latest_window_impl(std::move(meta), include_annotations,
                                  nullptr);
}
SceneWithOutputs SceneBuilder::build_latest_window_with_outputs(
    SceneMetadata meta, bool include_annotations) const {
  SceneWithOutputs result;
  result.scene = build_latest_window_impl(
      std::move(meta), include_annotations, &result.outputs);
  return result;
}
T4Scene SceneBuilder::build_range(SceneMetadata meta,
                                  std::optional<int64_t> start,
                                  std::optional<int64_t> end,
                                  bool include_annotations) const {
  return build_range_impl(std::move(meta), start, end,
                          include_annotations, nullptr);
}
SceneWithOutputs SceneBuilder::build_range_with_outputs(
    SceneMetadata meta, std::optional<int64_t> start,
    std::optional<int64_t> end, bool include_annotations) const {
  SceneWithOutputs result;
  result.scene = build_range_impl(std::move(meta), start, end,
                                  include_annotations, &result.outputs);
  return result;
}
int64_t SceneBuilder::window_retention_ns() const {
  const auto &config = impl_->config;
  if (!config.window)
    throw std::invalid_argument("window_retention_ns requires a window profile");
  auto lookback = [](const Rule &rule) {
    if (rule.method == Method::Interpolate && rule.gap_ns)
      return std::min(rule.limit_ns.value_or(*rule.gap_ns), *rule.gap_ns);
    return rule.limit_ns.value_or(0);
  };
  const auto odometry_ns = lookback(config.odometry.rule);
  auto support_ns = odometry_ns;
  if (config.steering)
    support_ns = std::max(support_ns, lookback(config.steering->rule));
  for (const auto &[key, input] : config.additional) {
    auto input_ns = lookback(input.rule);
    // Body-axis acceleration can need older odometry for its orientation.
    if (key == "acceleration" &&
        config.acceleration_options.axes != AccelerationFrame::Scene)
      input_ns = grid_time(input_ns, 1, odometry_ns);
    support_ns = std::max(support_ns, input_ns);
  }
  return grid_time(support_ns, config.history_steps, config.interval_ns);
}
void SceneBuilder::discard_before(int64_t cutoff) {
  std::lock_guard lock(impl_->mutex);
  if (impl_->discarded_before && cutoff <= *impl_->discarded_before)
    return;
  impl_->discarded_before = cutoff;
  auto drop = [&](auto &rows) {
    rows.erase(
        std::remove_if(rows.begin(), rows.end(),
                       [&](const auto &s) { return s.measured < cutoff; }),
        rows.end());
  };
  drop(impl_->motion);
  drop(impl_->steering);
  drop(impl_->indicator);
  drop(impl_->annotations);
  drop(impl_->traffic_lights);
  drop(impl_->acceleration);
  auto &routes = impl_->route;
  if (impl_->route_uses_receipt_time()) {
    std::shared_ptr<const RouteObservation> carry;
    std::optional<int64_t> last_receipt;
    for (const auto &route : routes) {
      if (route.received < cutoff &&
          (!last_receipt || route.received >= *last_receipt)) {
        last_receipt = route.received;
        carry = route.value;
      }
    }
    routes.erase(std::remove_if(routes.begin(), routes.end(),
                                [&](const auto &route) {
                                  return route.received < cutoff &&
                                         route.value != carry;
                                }),
                 routes.end());
  } else if (impl_->route_is_persistent()) {
    // Keep the winning persistent route for each possible receipt cutoff.
    Samples<std::shared_ptr<const RouteObservation>> prior;
    for (auto &route : routes)
      if (route.measured < cutoff)
        prior.push_back(std::move(route));
    drop(routes);
    std::stable_sort(prior.begin(), prior.end(), [](const auto &a, const auto &b) {
      return std::tie(a.received, a.measured) < std::tie(b.received, b.measured);
    });
    auto end = std::unique(prior.rbegin(), prior.rend(),
                           [](const auto &a, const auto &b) {
                             return a.received == b.received;
                           });
    prior.erase(prior.begin(), end.base());
    std::optional<int64_t> best_measurement;
    auto superseded = std::remove_if(prior.begin(), prior.end(), [&](const auto &route) {
      if (best_measurement && route.measured < *best_measurement)
        return true;
      best_measurement = route.measured;
      return false;
    });
    routes.insert(routes.begin(), std::make_move_iterator(prior.begin()),
                  std::make_move_iterator(superseded));
  } else
    drop(routes);
}
void SceneBuilder::reset() {
  std::lock_guard lock(impl_->mutex);
  impl_->motion.clear();
  impl_->steering.clear();
  impl_->indicator.clear();
  impl_->annotations.clear();
  impl_->traffic_lights.clear();
  impl_->route.clear();
  impl_->acceleration.clear();

  impl_->recording_index = {};
  impl_->discarded_before.reset();
}
std::vector<int64_t>
SceneBuilder::window_anchors(std::optional<int64_t> interval_ns) const {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->config.window)
    throw std::invalid_argument("window_anchors requires a window profile");
  const int64_t interval = interval_ns.value_or(impl_->config.interval_ns);
  if (interval <= 0)
    throw std::invalid_argument("anchor interval must be positive");
  const auto observations = eligible(impl_->motion, impl_->config.monotonic,
                                     Visibility::All, 0, {}, true,
                                     impl_->recording_index);
  if (observations.empty())
    return {};
  // A measurement is chosen when at least one request falls between it and
  // its successor. Iterating measurements also bounds work across long gaps.
  const auto first = observations.front()->measured,
             last = observations.back()->measured;
  std::vector<int64_t> anchors;
  for (size_t i = 0; i < observations.size(); ++i) {
    const auto stamp = observations[i]->measured;
    const auto remainder = distance(first, stamp) % uint64_t(interval);
    const auto wait = remainder ? uint64_t(interval) - remainder : 0;
    if (wait <= distance(last, stamp) &&
        (i + 1 == observations.size() ||
         wait < distance(observations[i + 1]->measured, stamp)))
      anchors.push_back(stamp);
  }
  return anchors;
}
std::vector<int64_t>
SceneBuilder::observation_timestamps_ns(const std::string &component) const {
  if (topic(component).empty())
    return {};
  std::lock_guard lock(impl_->mutex);
  const auto times = [&](const auto &rows, bool monotonic) {
    const auto observations = eligible(rows, monotonic, Visibility::All, 0, {},
                                       true, impl_->recording_index);
    std::vector<int64_t> stamps;
    stamps.reserve(observations.size());
    for (const auto *row : observations)
      stamps.push_back(row->measured);
    return stamps;
  };
  const auto monotonic = impl_->config.monotonic;
  if (component == "odometry")
    return times(impl_->motion, monotonic);
  if (component == "steering")
    return times(impl_->steering, monotonic);
  if (component == "indicator")
    return times(impl_->indicator, monotonic);
  if (component == "annotations")
    return times(impl_->annotations, monotonic);
  if (component == "traffic_lights")
    return times(impl_->traffic_lights, false);
  if (component == "route")
    return times(impl_->route, monotonic && !impl_->route_uses_receipt_time());
  return times(impl_->acceleration, monotonic);
}
std::vector<std::array<double, 3>> SceneBuilder::odometry_positions() const {
  std::lock_guard lock(impl_->mutex);
  const auto observations = eligible(impl_->motion, impl_->config.monotonic,
                                     Visibility::All, 0, {}, true,
                                     impl_->recording_index);
  std::vector<std::array<double, 3>> positions;
  positions.reserve(observations.size());
  for (const auto *row : observations) {
    const auto &position = row->value.position;
    positions.push_back({position.x(), position.y(), position.z()});
  }
  return positions;
}
std::string SceneBuilder::topic(const std::string &component) const {
  if (component == "odometry")
    return impl_->config.odometry.topic;
  if (component == "steering")
    return impl_->config.steering ? impl_->config.steering->topic
                                  : std::string{};
  auto it = impl_->config.additional.find(component);
  if (it != impl_->config.additional.end())
    return it->second.topic;
  if (component == "indicator" || component == "annotations" ||
      component == "traffic_lights" || component == "route" ||
      component == "acceleration")
    return {};
  throw std::invalid_argument("unknown ROS2 input component: " + component);
}
} // namespace t4scene::ros2::generation
