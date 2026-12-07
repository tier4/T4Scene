#pragma once

// A planner's output: candidate ego trajectories from a Scene's decision
// anchor.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <t4_scene/scene_types.hpp>
#include <utility>
#include <vector>

namespace t4scene {
namespace plan_detail {
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
inline void known_finite(const Array<double> &values, const char *message) {
  for (std::size_t i = 0; i < values.size(); ++i)
    require(!values.masked(i) && std::isfinite(values.data()[i]), message);
}
inline bool lower_hex(const std::string &text, std::size_t size) {
  if (text.size() != size)
    return false;
  for (char c : text)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  return true;
}
} // namespace plan_detail

// The Scene fields a planner may state it read, by T4Scene field name.
inline const std::vector<std::string> &plan_inputs() {
  static const std::vector<std::string> names{
      "ego",       "annotations",    "map",
      "routes",    "traffic_lights", "cameras",
      "lidar",     "goal_poses_3d",  "start_poses_3d",
      "model_data"};
  return names;
}

// scene_id and timestamp_ns name the Scene the planner read and its decision
// anchor, timestamps_ns[current_index]. Pose n of every candidate is at
// timestamp_ns + (n + 1) * interval_ns; the anchor pose is not stored. The
// poses do not change when the Scene is sliced or reanchored. scene_id
// identifies a sample within its source, so the key is unique only within one
// source; is_for compares the key and nothing else, and a caller holding Scenes
// of several sources scopes the lookup itself, for example by scene_sha256.
struct EgoPlan {
  std::string scene_id{};
  int64_t timestamp_ns{};
  int64_t interval_ns{};
  // float64 [K,N,3]: x, y in metres and yaw in radians, in the vehicle axes of
  // the ego pose at timestamp_ns. Candidate 0 is the plan the planner selects.
  Array<double> poses{};
  // float64 [K]; a higher score is preferred.
  std::optional<Array<double>> scores{};
  // The planner's turn decision, with the values of EgoSequence.turn_indicators
  // (unknown=0, disabled=1, left=2, right=3, hazard=4). Absent means it made
  // none, which differs from disabled.
  std::optional<int64_t> turn_indicator{};
  // SHA-256 (64 lowercase hex) of the stored Scene the plan was made from, as
  // read.
  std::optional<std::string> scene_sha256{};

  // Key a planner's poses to scene and its decision anchor.
  static EgoPlan for_scene(const T4Scene &scene, Array<double> poses,
                           int64_t interval_ns,
                           std::optional<Array<double>> scores = std::nullopt) {
    EgoPlan plan;
    plan.scene_id = scene.scene_metadata.scene_id;
    plan.timestamp_ns = scene.timestamps_ns.at(scene.current_index);
    plan.interval_ns = interval_ns;
    plan.poses = std::move(poses);
    plan.scores = std::move(scores);
    return plan;
  }
  // Whether this plan was made from scene at its decision anchor.
  bool is_for(const T4Scene &scene) const {
    return scene_id == scene.scene_metadata.scene_id &&
           scene.current_index < scene.timestamps_ns.size() &&
           timestamp_ns == scene.timestamps_ns.at(scene.current_index);
  }
  // int64 [N]: the time of each pose on the Scene's clock. Requires a valid
  // plan.
  Array<int64_t> timestamps_ns() const {
    validate();
    Array<int64_t> times({poses.shape()[1]});
    // Unsigned arithmetic: the offset can exceed int64 while the sum fits.
    for (std::size_t n = 0; n < times.size(); ++n)
      times.mutable_data()[n] = int64_t(uint64_t(timestamp_ns) +
                                        uint64_t(n + 1) * uint64_t(interval_ns));
    return times;
  }
  void validate() const {
    using namespace plan_detail;
    require(!scene_id.empty(), "plan scene_id must be a nonempty string");
    require(interval_ns > 0, "plan interval_ns must be positive");
    const auto &shape = poses.shape();
    require(shape.size() == 3 && shape[0] > 0 && shape[1] > 0 && shape[2] == 3,
            "plan poses must have shape [K,N,3] with K >= 1 and N >= 1");
    known_finite(poses, "plan poses must be known and finite");
    const auto limit = std::numeric_limits<int64_t>::max();
    // limit - timestamp_ns, which can exceed int64 for a negative anchor.
    const uint64_t headroom = uint64_t(limit) - uint64_t(timestamp_ns);
    require(shape[1] <= headroom / uint64_t(interval_ns),
            "plan pose times must fit in int64");
    if (scores) {
      require(scores->shape() == std::vector<uint64_t>{shape[0]},
              "plan scores must have one value per candidate");
      known_finite(*scores, "plan scores must be known and finite");
    }
    require(!turn_indicator || (*turn_indicator >= 0 && *turn_indicator <= 4),
            "plan turn_indicator must be a public indicator value");
    require(!scene_sha256 || lower_hex(*scene_sha256, 64),
            "plan scene_sha256 must be 64 lowercase hex characters");
  }
};

// What made a set of plans. Every field states one thing; none is free-form
// text.
struct PlanSource {
  std::string name{}; // Method name, the same across its revisions.
  std::optional<std::string>
      revision{}; // The model or code revision that made the plans.
  std::optional<std::string> training_data{}; // What it was trained on.
  // The Scene fields the planner read (from plan_inputs()), each once; empty:
  // not stated.
  std::vector<std::string> inputs{};
  std::optional<uint64_t> parameters{}; // The model's number of parameters.

  void validate() const {
    using plan_detail::require;
    require(!name.empty(), "plan source name must be a nonempty string");
    require(!revision || !revision->empty(),
            "plan source revision must be a nonempty string");
    require(!training_data || !training_data->empty(),
            "plan source training_data must be a nonempty string");
    std::set<std::string> seen;
    for (const auto &input : inputs) {
      const auto &known = plan_inputs();
      require(std::find(known.begin(), known.end(), input) != known.end(),
              "plan source inputs must be T4Scene input field names");
      require(seen.insert(input).second, "plan source inputs must not repeat");
    }
  }
};

// The plans of one planner over one source of Scenes, each for a different
// anchor. (scene_id, timestamp_ns) is unique only within a source.
struct EgoPlans {
  std::vector<EgoPlan> plans{};
  std::optional<PlanSource> source{}; // What made the plans.

  // The plan made from scene at its decision anchor; null if there is none.
  // The pointer is borrowed from this object. A linear scan: for many lookups,
  // index the plans once by (scene_id, timestamp_ns).
  const EgoPlan *find(const T4Scene &scene) const {
    for (const auto &plan : plans)
      if (plan.is_for(scene))
        return &plan;
    return nullptr;
  }
  void validate() const {
    if (source)
      source->validate();
    std::set<std::pair<std::string, int64_t>> keys;
    for (const auto &plan : plans) {
      plan.validate();
      plan_detail::require(
          keys.emplace(plan.scene_id, plan.timestamp_ns).second,
          "plans must have one plan per Scene anchor");
    }
  }
};

} // namespace t4scene
