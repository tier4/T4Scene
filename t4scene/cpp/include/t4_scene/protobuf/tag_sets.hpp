#pragma once

// Exchange time-ranged tag sets.
#include <t4_scene/protobuf/t4_scene.pb.h>
#include <t4_scene/tag_set.hpp>

namespace t4scene::protobuf {
namespace wire = ::t4scene::protobuf;

// Explicit snapshots, validated on both sides.
inline wire::TagSet to_proto(const ::t4scene::TagSet &tags) {
  tags.validate();
  wire::TagSet out;
  out.set_source(static_cast<wire::AnnotationSequence::Source>(tags.source));
  out.set_taxonomy_version(tags.taxonomy_version);
  out.set_vehicle_id(tags.vehicle_id);
  if (tags.producer)
    out.set_producer(*tags.producer);
  for (const auto &interval : tags.intervals) {
    auto *record = out.add_intervals();
    record->set_start_ns(interval.start_ns);
    record->set_end_ns(interval.end_ns);
    if (interval.key_ns)
      record->set_key_ns(*interval.key_ns);
    for (const auto &tag : interval.tags) {
      auto *item = record->add_tags();
      item->set_key(tag.first);
      item->set_value(tag.second);
    }
  }
  return out;
}

inline ::t4scene::TagSet from_proto(const wire::TagSet &in) {
  ::t4scene::TagSet out;
  out.source = static_cast<::t4scene::AnnotationSource>(in.source());
  out.taxonomy_version = in.taxonomy_version();
  out.vehicle_id = in.vehicle_id();
  if (in.has_producer())
    out.producer = in.producer();
  for (const auto &record : in.intervals()) {
    ::t4scene::TagInterval interval;
    interval.start_ns = record.start_ns();
    interval.end_ns = record.end_ns();
    if (record.has_key_ns())
      interval.key_ns = record.key_ns();
    for (const auto &tag : record.tags())
      interval.tags.emplace_back(tag.key(), tag.value());
    out.intervals.push_back(std::move(interval));
  }
  out.validate();
  return out;
}
} // namespace t4scene::protobuf
