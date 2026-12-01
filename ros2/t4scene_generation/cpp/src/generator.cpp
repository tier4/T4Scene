#include "config.hpp"
#include "observations.hpp"
#include <Eigen/Geometry>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include <rclcpp/logging.hpp>
#include <set>
#include <t4_scene/scene.hpp>
#include <t4scene_generation/generator.hpp>
#include <tuple>

namespace t4scene::ros2::generation {
namespace {
using Vec = Eigen::Vector3d;
struct Motion {
  Vec position;
  Eigen::Quaterniond rotation;
  Vec velocity, angular;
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
  return {blend(a.position, b.position, t), a.rotation.slerp(t, b.rotation),
          blend(a.velocity, b.velocity, t), blend(a.angular, b.angular, t)};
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
using GridSupport = std::pair<int64_t, int64_t>;
template <class T>
View<T> eligible(const Samples<T> &rows, bool monotonic, Visibility visibility,
                 int64_t anchor, std::optional<int64_t> received_through,
                 std::optional<GridSupport> support = {},
                 bool one_per_stamp = true) {
  const auto visible = [&](const Sample<T> &r) {
    return (!received_through || r.received <= *received_through) &&
           (visibility == Visibility::All ||
            (r.measured <= anchor &&
             (visibility != Visibility::AtAnchor || r.received <= anchor)));
  };
  View<T> selected;
  if (monotonic && support) {
    const auto lower = std::lower_bound(
        rows.begin(), rows.end(), support->first,
        [](const auto &row, int64_t t) { return row.measured < t; });
    auto end = rows.end();
    if (visibility != Visibility::All) {
      end = std::upper_bound(
          rows.begin(), rows.end(), anchor,
          [](int64_t t, const auto &row) { return t < row.measured; });
    }
    const auto first = std::min(lower, end);
    const auto last = std::upper_bound(
        first, end, support->second,
        [](int64_t t, const auto &row) { return t < row.measured; });
    selected.reserve(size_t(last - first) + 2);
    // Each grid row can only use its immediate visible neighbours. Keep one
    // sample on either edge for hold, nearest and interpolation.
    for (auto it = first; it != rows.begin();) {
      --it;
      if (visible(*it)) {
        selected.push_back(&*it);
        break;
      }
    }
    for (auto it = first; it != last; ++it)
      if (visible(*it))
        selected.push_back(&*it);
    for (auto it = last; it != end; ++it)
      if (visible(*it)) {
        selected.push_back(&*it);
        break;
      }
    return selected;
  }
  selected.reserve(rows.size());
  for (const auto &r : rows)
    if (visible(r))
      selected.push_back(&r);
  if (!monotonic) {
    std::stable_sort(selected.begin(), selected.end(),
                     [](const auto &a, const auto &b) {
                       return std::tie(a->measured, a->received) <
                              std::tie(b->measured, b->received);
                     });
    if (!one_per_stamp)
      return selected;
    // Keep the last eligible arrival at each duplicate stamp.
    auto end = std::unique(selected.rbegin(), selected.rend(),
                           [](const auto &a, const auto &b) {
                             return a->measured == b->measured;
                           });
    selected.erase(selected.begin(), end.base());
  }
  return selected;
}
template <class T>
std::optional<Sample<T>> select(const View<T> &rows, int64_t time,
                                const Rule &rule) {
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
T4Scene observation(int64_t measured) {
  T4Scene result;
  result.scene_metadata = {"observation"};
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
Samples<Vec> rotate_accelerations(const View<Accel> &input,
                                  const View<Motion> &motion,
                                  const Rule &rule) {
  Samples<Vec> output;
  for (const auto *s : input) {
    Vec value = s->value.vector;
    if (s->value.body) {
      auto odom = select(motion, s->measured, rule);
      if (!odom)
        continue;
      value = odom->value.rotation * value;
    }
    output.push_back({s->measured, s->received, value});
  }
  return output;
}
template <class Msg>
const Msg *pack_selected(T4Scene &scene,
                         const Samples<std::shared_ptr<const Msg>> &rows,
                         const Input &input, const Config &config,
                         int64_t anchor, std::optional<int64_t> through,
                         bool unrestricted_future,
                         bool measurement_order = true) {
  // Receipt-ordered route samples use their receipt time as the selection key.
  const bool by_receipt = input.rule.method == Method::LatestReceived;
  const auto visibility = by_receipt ? Visibility::All : config.visibility;
  const bool monotonic = measurement_order && !by_receipt && config.monotonic;
  const bool split = (visibility != Visibility::All || unrestricted_future) &&
                     scene.current_index + 1 < scene.size();
  const auto end = scene.timestamps_ns.at(scene.size() - 1);
  const auto past_support = GridSupport{scene.timestamps_ns.at(0),
                                        split ? anchor : end};
  const auto past = eligible(rows, monotonic, visibility, anchor, through,
                             past_support);
  const auto future = split
                          ? eligible(rows, monotonic, Visibility::All, anchor,
                                     unrestricted_future ? std::nullopt : through,
                                     GridSupport{scene.timestamps_ns.at(scene.current_index + 1), end})
                          : View<std::shared_ptr<const Msg>>{};
  const auto rule = by_receipt ? Rule{Method::Previous, {}, {}} : input.rule;
  std::optional<int64_t> current_receipt_cutoff;
  if (by_receipt && config.window &&
      config.visibility == Visibility::DecisionSnapshot)
    current_receipt_cutoff = through;
  std::vector<const Msg *> selected;
  selected.reserve(scene.size());
  for (size_t i = 0; i < scene.size(); ++i) {
    const auto cutoff = i == scene.current_index && current_receipt_cutoff
                            ? *current_receipt_cutoff
                            : scene.timestamps_ns.at(i);
    const auto sample =
        select(split && i > scene.current_index ? future : past, cutoff, rule);
    selected.push_back(sample ? sample->value.get() : nullptr);
  }
  pack(scene, selected);
  return selected.at(scene.current_index);
}
using Lights = autoware_perception_msgs::msg::TrafficLightGroupArray;
// A message is a partial update: several recognizers can publish the topic,
// each with its own groups. previous_per_group therefore hands every message
// within the limit to pack(), newest first, which keeps each group's latest.
// Messages with one stamp all stay, the later arrival first.
void pack_lights(T4Scene &scene,
                 const Samples<std::shared_ptr<const Lights>> &rows,
                 const Input &input, const Config &config, int64_t anchor,
                 std::optional<int64_t> through, bool unrestricted_future) {
  if (input.rule.method != Method::PreviousPerGroup) {
    pack_selected(scene, rows, input, config, anchor, through,
                  unrestricted_future, false);
    return;
  }
  const auto past =
      eligible(rows, false, config.visibility, anchor, through, {}, false);
  const bool split =
      (config.visibility != Visibility::All || unrestricted_future) &&
      scene.current_index + 1 < scene.size();
  const auto future =
      split ? eligible(rows, false, Visibility::All, anchor,
                       unrestricted_future ? std::nullopt : through, {}, false)
            : View<std::shared_ptr<const Lights>>{};
  std::vector<std::vector<const Lights *>> selected(scene.size());
  for (size_t i = 0; i < scene.size(); ++i) {
    const auto &view = split && i > scene.current_index ? future : past;
    const auto time = scene.timestamps_ns.at(i);
    auto it = std::upper_bound(
        view.begin(), view.end(), time,
        [](int64_t t, const auto &s) { return t < s->measured; });
    while (it != view.begin()) {
      --it;
      if (input.rule.limit_ns &&
          distance((*it)->measured, time) > uint64_t(*input.rule.limit_ns))
        break;
      selected[i].push_back((*it)->value.get());
    }
  }
  pack(scene, selected);
}
} // namespace
struct SceneBuilder::Impl {
  Config config;
  mutable std::mutex mutex;
  Samples<Motion> motion;
  Samples<double> steering;
  Samples<
      std::shared_ptr<const autoware_vehicle_msgs::msg::TurnIndicatorsReport>>
      indicator;
  Samples<std::shared_ptr<const Annotations>> annotations;
  Samples<std::shared_ptr<
      const autoware_perception_msgs::msg::TrafficLightGroupArray>>
      traffic_lights;
  Samples<std::shared_ptr<const RouteObservation>> route;
  Samples<Accel> acceleration;
  std::optional<int64_t> discarded_before, live_before;
  std::set<std::string> unbounded_previous_topics;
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

  bool lights_are_persistent_per_group() const {
    const auto input = config.additional.find("traffic_lights");
    return input != config.additional.end() &&
           input->second.rule.method == Method::PreviousPerGroup &&
           !input->second.rule.limit_ns;
  }

  template <class T, class Read>
  bool admit(Samples<T> &rows, const std::string &topic, int64_t received,
             Read read, bool allow_before_cutoff = false,
             bool measurement_order = true, bool ignore_live_cutoff = false) {
    if (topic.empty())
      return false;
    try {
      auto [measured, value] = read();
      std::unique_lock lock(mutex);
      const bool late_previous = !allow_before_cutoff && live_before &&
                                 measured < *live_before &&
                                 unbounded_previous_topics.count(topic);
      const auto cutoff = late_previous || ignore_live_cutoff
                              ? discarded_before
                              : std::max(discarded_before, live_before);
      const bool before_cutoff = !allow_before_cutoff && cutoff && measured < *cutoff;
      const bool non_increasing = measurement_order && config.monotonic &&
                                  !rows.empty() &&
                                  measured <= rows.back().measured;
      if (!before_cutoff && !non_increasing) {
        // A delayed, newer measurement can replace the one row retained to
        // the left of a live window. This also bounds memory at a paused anchor.
        if (late_previous && !measurement_order) {
          // Pruning keeps the predecessor of an unordered stream at the front.
          if (rows.empty() || rows.front().measured >= *live_before)
            rows.insert(rows.begin(), {measured, received, std::move(value)});
          else if (std::tie(measured, received) <
                   std::tie(rows.front().measured, rows.front().received))
            return false;
          else
            rows.front() = {measured, received, std::move(value)};
        } else if (late_previous && !rows.empty())
          rows.back() = {measured, received, std::move(value)};
        else
          rows.push_back({measured, received, std::move(value)});
        return true;
      }
      if (config.monotonic && topic == config.odometry.topic) {
        const auto now = std::chrono::steady_clock::now();
        if (!last_odometry_warning ||
            now - *last_odometry_warning >= std::chrono::seconds(5)) {
          last_odometry_warning = now;
          const auto boundary =
              before_cutoff ? *cutoff : rows.back().measured;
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

  explicit Impl(Config c) : config(std::move(c)) {
    const auto remember = [&](const Input &input) {
      if (input.rule.method == Method::Previous && !input.rule.limit_ns)
        unbounded_previous_topics.insert(input.topic);
    };
    remember(config.odometry);
    if (config.steering)
      remember(*config.steering);
    for (const auto &[name, input] : config.additional)
      if (name != "route")
        remember(input);
  }
  T4Scene range(std::optional<int64_t> start, std::optional<int64_t> end,
                SceneMetadata meta) const {
    if (config.window)
      throw std::invalid_argument("range generation requires a range profile");
    std::optional<int64_t> first, last;
    for (const auto &r : motion) {
      if ((start && r.measured < *start) || (end && r.measured >= *end))
        continue;
      if (!first || r.measured < *first)
        first = r.measured;
      if (!last || r.measured > *last)
        last = r.measured;
    }
    if (!first)
      throw std::runtime_error("no reference odometry in requested range");
    const auto step = config.interval_ns;
    const auto steps =
        distance(end ? *end - 1 : *last, *first) / uint64_t(step);
    if (steps >= uint64_t(std::numeric_limits<int64_t>::max()))
      throw std::length_error("range too large");
    return build({*first, step, size_t(steps + 1), 0}, std::move(meta));
  }
  T4Scene build(Grid grid, SceneMetadata metadata,
                std::optional<int64_t> received_through = {},
                autoware_planning_msgs::msg::LaneletRoute::ConstSharedPtr
                    *active_route = nullptr,
                bool unrestricted_future = false) const {
    const auto n = grid.count;
    const auto anchor = grid_time(grid.first, grid.current, grid.step);
    const auto visibility = config.visibility;
    const auto end = grid_time(grid.first, n - 1, grid.step);
    const bool separate_future =
        (visibility != Visibility::All || unrestricted_future) &&
        n > grid.current + 1;
    const auto future_through =
        unrestricted_future ? std::nullopt : received_through;
    const auto past_support =
        GridSupport{grid.first, separate_future ? anchor : end};
    const auto future_support =
        GridSupport{separate_future ? grid_time(anchor, 1, grid.step) : end, end};
    // Body-frame acceleration samples can query odometry outside the Scene grid.
    const bool align_acceleration = config.additional.count("acceleration") != 0;
    const auto past_motion = eligible(
        motion, config.monotonic, visibility, anchor, received_through,
        align_acceleration ? std::nullopt : std::optional{past_support});
    const auto past_steer = eligible(steering, config.monotonic, visibility,
                                    anchor, received_through, past_support);
    const auto future_motion =
        separate_future
            ? eligible(motion, config.monotonic, Visibility::All, anchor,
                       future_through,
                       align_acceleration ? std::nullopt : std::optional{future_support})
            : View<Motion>{};
    const auto future_steer =
        separate_future ? eligible(steering, config.monotonic, Visibility::All,
                                   anchor, future_through, future_support)
                        : View<double>{};
    T4Scene scene;
    scene.scene_metadata = std::move(metadata);
    scene.current_index = grid.current;
    scene.timestamps_ns = Array<int64_t>({n});
    auto &ego = scene.ego.emplace();
    auto &poses = ego.poses_3d.emplace(std::vector<uint64_t>{n, 4, 4});
    auto &vel = ego.velocities_3d.emplace(std::vector<uint64_t>{n, 3});
    auto &ang = ego.angular_velocities_3d.emplace(std::vector<uint64_t>{n, 3});
    auto &odom_time =
        ego.odometry_timestamps_ns.emplace(std::vector<uint64_t>{n});
    std::vector<uint8_t> missing_motion(n, 1), missing_steer(n, 1);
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
    if (config.steering) {
      mask_row(*ego.tire_steering_angles, missing_steer, 1);
      mask_row(*ego.tire_steering_timestamps_ns, missing_steer, 1);
    }
    if (auto it = config.additional.find("indicator");
        it != config.additional.end())
      pack_selected(scene, indicator, it->second, config, anchor,
                    received_through, unrestricted_future);
    if (auto it = config.additional.find("annotations");
        it != config.additional.end())
      pack_selected(scene, annotations, it->second, config, anchor,
                    received_through, unrestricted_future);
    if (auto it = config.additional.find("traffic_lights");
        it != config.additional.end())
      pack_lights(scene, traffic_lights, it->second, config, anchor,
                  received_through, unrestricted_future);
    if (auto it = config.additional.find("route");
        it != config.additional.end()) {
      const auto *selected = pack_selected(scene, route, it->second, config,
                                           anchor, received_through,
                                           unrestricted_future);
      if (active_route && selected)
        *active_route = selected->source;
    }
    if (auto it = config.additional.find("acceleration");
        it != config.additional.end()) {
      auto aligned = [&](Visibility visibility, const View<Motion> &odometry,
                         std::optional<int64_t> through) {
        auto samples = eligible(acceleration, config.monotonic, visibility,
                                anchor, through);
        return rotate_accelerations(samples, odometry, config.odometry.rule);
      };
      auto past = aligned(visibility, past_motion, received_through);
      auto future = separate_future ? aligned(Visibility::All, future_motion, future_through)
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
    return scene;
  }
};
SceneBuilder::SceneBuilder(const std::filesystem::path &config)
    : impl_(std::make_unique<Impl>(load_config(config))) {}
SceneBuilder::SceneBuilder(const std::filesystem::path &path,
                           uint32_t future_steps)
    : SceneBuilder(path) {
  if (!impl_->config.window)
    throw std::invalid_argument("future steps require a window profile");
  impl_->config.future_steps = future_steps;
}
SceneBuilder::~SceneBuilder() = default;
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
    const autoware_vehicle_msgs::msg::TurnIndicatorsReport &msg) const {
  if (msg.report > 3)
    throw std::invalid_argument("invalid turn indicator");
  auto scene = observation(measurement_time(msg.stamp));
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
  return impl_->admit(impl_->annotations, topic("annotations"), received, [&] {
    if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
      throw std::invalid_argument("unexpected annotations frame");
    auto objects = read_annotations(msg);
    const auto stamp = objects.timestamp_ns.value();
    return std::pair{stamp,
                     std::make_shared<const Annotations>(std::move(objects))};
  });
}
T4Scene SceneBuilder::convert(
    const autoware_perception_msgs::msg::TrackedObjects &msg) const {
  if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
    throw std::invalid_argument("unexpected annotations frame");
  auto objects = read_annotations(msg);
  auto scene = observation(objects.timestamp_ns.value());
  pack(scene, std::move(objects));
  scene.validate();
  return scene;
}
bool SceneBuilder::ingest(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg,
    int64_t received) {
  // Several recognizers can publish this topic, so stamps interleave. Keep
  // every message in every timestamp order and sort at selection.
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
      false, false, impl_->lights_are_persistent_per_group());
}
T4Scene SceneBuilder::convert(
    const autoware_perception_msgs::msg::TrafficLightGroupArray &msg) const {
  check_observation(msg);
  auto scene = observation(measurement_time(msg.stamp));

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
T4Scene SceneBuilder::convert(
    const autoware_planning_msgs::msg::LaneletRoute &msg) const {
  if (frame_name(msg.header.frame_id) != impl_->config.scene_frame)
    throw std::invalid_argument("unexpected route frame");
  const auto route = read_route(msg);
  auto scene = observation(*route.route.timestamp_ns);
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
T4Scene SceneBuilder::convert(const nav_msgs::msg::Odometry &msg) const {
  auto time = measurement_time(msg.header.stamp);
  auto scene = observation(time);
  auto &ego = scene.ego.emplace();
  auto &p = ego.poses_3d.emplace(std::vector<uint64_t>{1, 4, 4});
  auto &v = ego.velocities_3d.emplace(std::vector<uint64_t>{1, 3});
  auto &w = ego.angular_velocities_3d.emplace(std::vector<uint64_t>{1, 3});
  write_motion(p, v, w, 0, read_motion(msg, impl_->config));
  ego.odometry_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene SceneBuilder::convert(
    const autoware_vehicle_msgs::msg::SteeringReport &msg) const {
  if (!std::isfinite(msg.steering_tire_angle))
    throw std::invalid_argument("invalid steering angle");
  auto scene = observation(measurement_time(msg.stamp));
  auto &ego = scene.ego.emplace();
  ego.tire_steering_angles =
      Array<double>::from_values({msg.steering_tire_angle}, {1});
  ego.tire_steering_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene SceneBuilder::convert(
    const geometry_msgs::msg::AccelWithCovarianceStamped &msg) const {
  const auto time = measurement_time(msg.header.stamp);
  auto accel = read_acceleration(msg, impl_->config);
  if (accel.body) {
    std::lock_guard lock(impl_->mutex);
    const auto support = eligible(impl_->motion, impl_->config.monotonic,
                                  impl_->config.visibility, time, {});
    auto orientation = select(support, time, impl_->config.odometry.rule);
    if (!orientation)
      throw std::invalid_argument(
          "body acceleration needs odometry at its measurement time");
    accel.vector = orientation->value.rotation * accel.vector;
  }
  auto scene = observation(time);
  auto &ego = scene.ego.emplace();
  ego.accelerations_3d = Array<double>::from_values(
      {accel.vector.x(), accel.vector.y(), accel.vector.z()}, {1, 3});
  ego.acceleration_timestamps_ns = scene.timestamps_ns;
  return scene;
}
T4Scene
SceneBuilder::build_window(int64_t anchor, SceneMetadata meta,
                           std::optional<int64_t> received_through) const {
  std::lock_guard lock(impl_->mutex);
  return impl_->build(window_grid(impl_->config, anchor), std::move(meta),
                      received_through);
}
WindowWithRoute SceneBuilder::build_window_with_route(
    int64_t anchor, SceneMetadata meta,
    std::optional<int64_t> received_through) const {
  std::lock_guard lock(impl_->mutex);
  WindowWithRoute window;
  window.scene =
      impl_->build(window_grid(impl_->config, anchor), std::move(meta),
                   received_through, &window.active_route);
  return window;
}
T4Scene SceneBuilder::build_recorded_window(int64_t anchor,
                                           SceneMetadata meta) const {
  std::lock_guard lock(impl_->mutex);
  const auto grid = window_grid(impl_->config, anchor);
  const auto motion = eligible(impl_->motion, impl_->config.monotonic,
                               Visibility::All, anchor, {},
                               GridSupport{anchor, anchor});
  const auto reference = std::find_if(motion.begin(), motion.end(),
                                      [anchor](const auto *observation) {
                                        return observation->measured == anchor;
                                      });
  if (reference == motion.end())
    throw std::invalid_argument("recorded window requires an odometry anchor");
  return impl_->build(grid, std::move(meta), (*reference)->received, nullptr,
                      true);
}
T4Scene SceneBuilder::build_latest_window(SceneMetadata meta) const {
  std::lock_guard lock(impl_->mutex);
  if (impl_->motion.empty())
    throw std::runtime_error("no odometry anchor");
  auto latest = std::max_element(
      impl_->motion.begin(), impl_->motion.end(),
      [](const auto &a, const auto &b) { return a.measured < b.measured; });
  return impl_->build(window_grid(impl_->config, latest->measured),
                      std::move(meta));
}
T4Scene SceneBuilder::build_range(SceneMetadata meta,
                                  std::optional<int64_t> start,
                                  std::optional<int64_t> end) const {
  std::lock_guard lock(impl_->mutex);
  if (start && end && *start >= *end)
    throw std::invalid_argument("build_range requires start < end");
  return impl_->range(start, end, std::move(meta));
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
  prune_before(cutoff, false);
}
void SceneBuilder::prune_window(int64_t anchor_ns) {
  if (!impl_->config.monotonic)
    throw std::invalid_argument("prune_window requires received_monotonic input");
  prune_before(grid_time(anchor_ns, -1, window_retention_ns()), true);
}
void SceneBuilder::prune_before(int64_t cutoff, bool keep_previous) {
  std::lock_guard lock(impl_->mutex);
  auto &watermark = keep_previous ? impl_->live_before : impl_->discarded_before;
  if (watermark && cutoff <= *watermark)
    return;
  watermark = cutoff;
  auto drop = [&](auto &rows, const std::string &source = {},
                  bool measurement_order = true) {
    auto first_to_drop = rows.begin();
    if (keep_previous && impl_->unbounded_previous_topics.count(source)) {
      if (measurement_order) {
        const auto first = std::lower_bound(
            rows.begin(), rows.end(), cutoff,
            [](const auto &row, int64_t time) { return row.measured < time; });
        if (first != rows.begin())
          rows.erase(rows.begin(), std::prev(first));
        return;
      }
      auto predecessor = rows.end();
      for (auto it = rows.begin(); it != rows.end(); ++it)
        if (it->measured < cutoff &&
            (predecessor == rows.end() ||
             std::tie(predecessor->measured, predecessor->received) <=
                 std::tie(it->measured, it->received)))
          predecessor = it;
      if (predecessor != rows.end()) {
        std::rotate(rows.begin(), predecessor, std::next(predecessor));
        ++first_to_drop;
      }
    }
    rows.erase(
        std::remove_if(first_to_drop, rows.end(),
                       [&](const auto &s) { return s.measured < cutoff; }),
        rows.end());
  };
  drop(impl_->motion, topic("odometry"));
  drop(impl_->steering, topic("steering"));
  drop(impl_->indicator, topic("indicator"));
  drop(impl_->annotations, topic("annotations"));
  if (!keep_previous || !impl_->lights_are_persistent_per_group())
    drop(impl_->traffic_lights, topic("traffic_lights"), false);
  drop(impl_->acceleration, topic("acceleration"));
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

  impl_->discarded_before.reset();
  impl_->live_before.reset();
}
std::vector<int64_t>
SceneBuilder::window_anchors(std::optional<int64_t> interval_ns) const {
  std::lock_guard lock(impl_->mutex);
  if (!impl_->config.window)
    throw std::invalid_argument("window_anchors requires a window profile");
  const int64_t interval = interval_ns.value_or(impl_->config.interval_ns);
  if (interval <= 0)
    throw std::invalid_argument("anchor interval must be positive");
  const auto observations =
      eligible(impl_->motion, impl_->config.monotonic, Visibility::All, 0, {});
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
  const auto times = [](const auto &rows, bool monotonic) {
    const auto observations = eligible(rows, monotonic, Visibility::All, 0, {});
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
  const auto observations =
      eligible(impl_->motion, impl_->config.monotonic, Visibility::All, 0, {});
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
