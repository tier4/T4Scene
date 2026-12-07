#pragma once

// Exchange a planner's ego plans.
#include <t4_scene/plan.hpp>
#include <t4_scene/protobuf/ego_plan.pb.h>
#include <t4_scene/protobuf/scene.hpp>

namespace t4scene::protobuf {
namespace record_io {
inline void write(const ::t4scene::EgoPlan &in, wire::EgoPlan &out) {
  out.set_scene_id(in.scene_id);
  out.set_timestamp_ns(in.timestamp_ns);
  out.set_interval_ns(in.interval_ns);
  write(in.poses, *out.mutable_poses());
  if (in.scores) {
    write(*in.scores, *out.mutable_scores());
  }
  if (in.turn_indicator) {
    out.set_turn_indicator(*in.turn_indicator);
  }
  if (in.scene_sha256) {
    out.set_scene_sha256(*in.scene_sha256);
  }
}
inline void write(const ::t4scene::PlanSource &in, wire::PlanSource &out) {
  out.set_name(in.name);
  if (in.revision) {
    out.set_revision(*in.revision);
  }
  if (in.training_data) {
    out.set_training_data(*in.training_data);
  }
  for (const auto &input : in.inputs) {
    out.add_inputs(input);
  }
  if (in.parameters) {
    out.set_parameters(*in.parameters);
  }
}
inline ::t4scene::PlanSource read(const wire::PlanSource &in) {
  ::t4scene::PlanSource out;
  out.name = in.name();
  if (in.has_revision()) {
    out.revision = in.revision();
  }
  if (in.has_training_data()) {
    out.training_data = in.training_data();
  }
  out.inputs.assign(in.inputs().begin(), in.inputs().end());
  if (in.has_parameters()) {
    out.parameters = in.parameters();
  }
  return out;
}
inline ::t4scene::EgoPlan read(const wire::EgoPlan &in) {
  require(in.has_poses(), "plan poses must be present");
  require(in.has_timestamp_ns(), "plan timestamp_ns must be present");
  ::t4scene::EgoPlan out;
  out.scene_id = in.scene_id();
  out.timestamp_ns = in.timestamp_ns();
  out.interval_ns = in.interval_ns();
  out.poses = read_array<double>(in.poses());
  if (in.has_scores()) {
    out.scores = read_array<double>(in.scores());
  }
  if (in.has_turn_indicator()) {
    out.turn_indicator = in.turn_indicator();
  }
  if (in.has_scene_sha256()) {
    out.scene_sha256 = in.scene_sha256();
  }
  return out;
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
