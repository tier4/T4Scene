#pragma once

// Exchange time-ranged tag sets.
#include <t4_scene/protobuf/t4_scene.pb.h>
#include <t4_scene/tag_set.hpp>

namespace t4scene::protobuf {
namespace wire = ::t4scene::protobuf;

inline void write_tag(const ::t4scene::Tag &tag, wire::Tag &out) {
  out.Clear();
  out.set_key(tag.key);
  out.set_value(tag.value);
  if (const auto *at = std::get_if<int64_t>(&tag.timing))
    out.set_at_ns(*at);
  else if (const auto *span =
               std::get_if<::t4scene::TagInterval>(&tag.timing)) {
    auto *interval = out.mutable_interval();
    interval->set_start_ns(span->start_ns);
    interval->set_end_ns(span->end_ns);
    if (span->key_ns)
      interval->set_key_ns(*span->key_ns);
  }
}
inline ::t4scene::Tag read_tag(const wire::Tag &in) {
  ::t4scene::Tag tag{in.key(), in.value()};
  if (in.timing_case() == wire::Tag::kAtNs)
    tag.timing = in.at_ns();
  else if (in.has_interval()) {
    const auto &i = in.interval();
    tag.timing = ::t4scene::TagInterval{
        i.start_ns(), i.end_ns(),
        i.has_key_ns() ? std::optional{i.key_ns()} : std::nullopt};
  }
  return tag;
}
inline wire::TagSet to_proto(const ::t4scene::TagSet &tags) {
  validate_tags(tags);
  wire::TagSet out;
  for (const auto &tag : tags)
    write_tag(tag, *out.add_tags());
  return out;
}
inline ::t4scene::TagSet from_proto(const wire::TagSet &in) {
  ::t4scene::TagSet out;
  for (const auto &tag : in.tags())
    out.push_back(read_tag(tag));
  validate_tags(out);
  return out;
}
} // namespace t4scene::protobuf
