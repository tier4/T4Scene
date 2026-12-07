#pragma once

// Time-ranged labels of a drive, kept apart from Scenes and projected onto
// them.
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <t4_scene/scene_ops.hpp>
#include <t4_scene/scene_types.hpp>
#include <utility>
#include <vector>

namespace t4scene {
namespace tag_detail {
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}
// Nonempty without surrounding whitespace, by the rule Scene tags use (Python
// strip()).
inline bool trimmed(const std::string &value) {
  return !value.empty() && !scene_detail::tag_boundary_space(value);
}
} // namespace tag_detail

// Labels of [start_ns, end_ns) on the recording clock; end_ns == start_ns is
// one instant. Values' vocabulary is the source's.
struct TagInterval {
  int64_t start_ns{};
  int64_t end_ns{};
  std::vector<std::pair<std::string, std::string>> tags{};
  std::optional<int64_t> key_ns{};

  void validate() const {
    using tag_detail::require;
    require(end_ns >= start_ns,
            "tag interval end_ns must not precede start_ns");
    require(!key_ns || (*key_ns >= start_ns && *key_ns <= end_ns),
            "tag interval key_ns must lie within the interval");
    require(!tags.empty(), "a tag interval needs at least one tag");
    std::set<std::pair<std::string, std::string>> seen;
    for (const auto &tag : tags) {
      require(tag_detail::trimmed(tag.first) &&
                  tag.first.find(':') == std::string::npos,
              "a tag key must be nonempty, without surrounding spaces or ':'");
      require(tag_detail::trimmed(tag.second),
              "a tag value must be nonempty without surrounding spaces");
      require(seen.insert(tag).second, "a tag is listed twice in one interval");
    }
  }
  bool contains(int64_t time_ns) const {
    return end_ns == start_ns ? time_ns == start_ns
                              : start_ns <= time_ns && time_ns < end_ns;
  }
  // Whether the interval shares a time with [first_ns, last_ns].
  bool meets(int64_t first_ns, int64_t last_ns) const {
    return end_ns == start_ns ? first_ns <= start_ns && start_ns <= last_ns
                              : start_ns <= last_ns && end_ns > first_ns;
  }
};

enum class TagScope { Window, Anchor };

// One source's labels of one drive, with the tool and version in producer; intervals may overlap and need no order.
struct TagSet {
  AnnotationSource source{}; // Who made the labels; not Unspecified.
  std::string taxonomy_version{};
  std::string vehicle_id{};
  std::vector<TagInterval> intervals{};
  std::optional<std::string> producer{};

  void validate() const {
    tag_detail::require(source > AnnotationSource::Unspecified &&
                            source <= AnnotationSource::AutoLabel,
                        "tag set source must be human, online or auto_label");
    tag_detail::require(tag_detail::trimmed(taxonomy_version),
                        "tag set taxonomy_version must be nonempty");
    tag_detail::require(tag_detail::trimmed(vehicle_id),
                        "tag set vehicle_id must be nonempty");
    for (const auto &interval : intervals)
      interval.validate();
  }
  // key:value tags of the intervals that meet the Scene (Window) or hold its
  // anchor (Anchor), first appearance first, each once. The caller chooses the
  // set of the Scene's drive; vehicle IDs are not compared.
  std::vector<std::string> scene_tags(const T4Scene &scene,
                                      TagScope scope = TagScope::Window) const {
    tag_detail::require(scene.size() > 0, "a Scene needs timestamps");
    const auto first = scene.timestamps_ns.at(0);
    const auto last = scene.timestamps_ns.at(scene.size() - 1);
    const auto anchor = scene.timestamps_ns.at(scene.current_index);
    std::vector<std::string> out;
    for (const auto &interval : intervals) {
      const bool selected = scope == TagScope::Window
                                ? interval.meets(first, last)
                                : interval.contains(anchor);
      if (!selected)
        continue;
      for (const auto &tag : interval.tags)
        out.push_back(tag.first + ":" + tag.second);
    }
    return scene_detail::normalized_tags(out);
  }
};

} // namespace t4scene
