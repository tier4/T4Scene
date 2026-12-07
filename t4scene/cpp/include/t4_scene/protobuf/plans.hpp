#pragma once

// Exchange a planner's ego plans.
#include <t4_scene/plan.hpp>
#include <t4_scene/protobuf/planning_output.pb.h>
#include <t4_scene/protobuf/scene.hpp>

namespace t4scene::protobuf {
namespace record_io {
inline void write(const ::t4scene::EgoPlan &in, wire::EgoPlan &out) {
  out.set_scene_id(in.scene_id);
  out.set_timestamp_ns(in.timestamp_ns);
  write(in.planning_output(), *out.mutable_planning_output());
}
inline void write(const ::t4scene::PlanSource &in, wire::PlanSource &out) {
  out.set_name(in.name);
  if (in.revision) {
    out.set_revision(*in.revision);
  }
}
inline ::t4scene::PlanSource read(const wire::PlanSource &in) {
  ::t4scene::PlanSource out;
  out.name = in.name();
  if (in.has_revision()) {
    out.revision = in.revision();
  }
  return out;
}
inline ::t4scene::EgoPlan read(const wire::EgoPlan &in) {
  require(in.has_timestamp_ns(), "plan timestamp_ns must be present");
  auto value = read(in.planning_output());
  return {in.scene_id(),           in.timestamp_ns(),
          value.interval_ns,       std::move(value.poses),
          std::move(value.scores), value.turn_indicator};
}
} // namespace record_io

// Explicit snapshots, validated on both sides. Decoded arrays own their
// storage.
inline wire::EgoPlan to_proto(const ::t4scene::EgoPlan &plan) {
  plan.validate();
  wire::EgoPlan message;
  record_io::write(plan, message);
  return message;
}
inline ::t4scene::EgoPlan from_proto(const wire::EgoPlan &message) {
  auto plan = record_io::read(message);
  plan.validate();
  return plan;
}
inline wire::EgoPlans to_proto(const ::t4scene::EgoPlans &plans) {
  plans.validate();
  wire::EgoPlans message;
  if (plans.source) {
    record_io::write(*plans.source, *message.mutable_source());
  }
  for (const auto &plan : plans.plans) {
    record_io::write(plan, *message.add_plans());
  }
  return message;
}
inline ::t4scene::EgoPlans from_proto(const wire::EgoPlans &message) {
  ::t4scene::EgoPlans plans;
  if (message.has_source()) {
    plans.source = record_io::read(message.source());
  }
  for (const auto &plan : message.plans()) {
    plans.plans.push_back(record_io::read(plan));
  }
  plans.validate();
  return plans;
}
} // namespace t4scene::protobuf
