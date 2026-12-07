#pragma once

// Exchange time-ranged tag sets.
#include <google/protobuf/unknown_field_set.h>
#include <google/protobuf/wire_format_lite.h>
#include <t4_scene/protobuf/t4_scene.pb.h>
#include <t4_scene/protobuf/tags.pb.h>
#include <t4_scene/tag_set.hpp>

namespace t4scene::protobuf {
namespace wire = ::t4scene::protobuf;

inline void write_tag(const ::t4scene::TagGroup &tag, wire::TagGroup &out) {
  out.Clear();
  for (const auto &pair : tag.values) {
    auto *v = out.add_values();
    v->set_key(pair.key);
    v->set_value(pair.value);
  }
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
inline ::t4scene::TagGroup read_tag(const wire::TagGroup &in) {
  ::t4scene::TagGroup tag;
  for (const auto &v : in.values())
    tag.values.push_back({v.key(), v.value()});
  if (in.timing_case() == wire::TagGroup::kAtNs)
    tag.timing = in.at_ns();
  else if (in.has_interval()) {
    const auto &i = in.interval();
    tag.timing = ::t4scene::TagInterval{
        i.start_ns(), i.end_ns(),
        i.has_key_ns() ? std::optional{i.key_ns()} : std::nullopt};
  }
  return tag;
}
inline wire::T4SceneTags to_proto(const ::t4scene::T4SceneTags &tags) {
  validate_tags(tags);
  wire::T4SceneTags out;
  out.set_scene_id(tags.scene_id);
  if (tags.tag_taxonomy) {
    auto *v = out.mutable_tag_taxonomy();
    v->set_version(tags.tag_taxonomy->version);
    if (tags.tag_taxonomy->description)
      v->set_description(*tags.tag_taxonomy->description);
  }
  for (const auto &tag : tags.tags)
    write_tag(tag, *out.add_tags());
  return out;
}
inline ::t4scene::T4SceneTags from_proto(const wire::T4SceneTags &in) {
  ::t4scene::T4SceneTags out;
  for (const auto &tag : in.tags())
    out.tags.push_back(read_tag(tag));
  out.scene_id = in.scene_id();
  if (in.has_tag_taxonomy()) {
    auto &v = out.tag_taxonomy.emplace();
    v.version = in.tag_taxonomy().version();
    if (in.tag_taxonomy().has_description())
      v.description = in.tag_taxonomy().description();
  }
  validate_tags(out);
  return out;
}
inline ::t4scene::T4SceneTags
tags_from_legacy_scene(const wire::T4Scene &scene) {
  const auto &in = scene.scene_metadata();
  ::t4scene::T4SceneTags out{in.scene_id(), {}};
  // Released v0.1.0 used field 3 for repeated UTF-8 strings.
  std::vector<std::string> legacy;
  const auto &unknown = in.GetReflection()->GetUnknownFields(in);
  for (int i = 0; i < unknown.field_count(); ++i) {
    const auto &field = unknown.field(i);
    if (field.number() == 3 &&
        field.type() == google::protobuf::UnknownField::TYPE_LENGTH_DELIMITED) {
      const auto &label = field.length_delimited();
      using google::protobuf::internal::WireFormatLite;
      ::t4scene::scene_detail::require(
          WireFormatLite::VerifyUtf8String(label.data(), label.size(),
                                           WireFormatLite::PARSE,
                                           "SceneMetadata.tags"),
          "legacy tag must contain UTF-8");
      legacy.push_back(label);
    }
  }
  for (const auto &item : ::t4scene::scene_detail::normalized_tags(legacy)) {
    auto split = item.find(':');
    out.tags.push_back({{{item.substr(0, split), item.substr(split + 1)}}});
  }
  return out;
}
} // namespace t4scene::protobuf
