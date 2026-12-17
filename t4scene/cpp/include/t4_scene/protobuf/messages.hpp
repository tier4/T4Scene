#pragma once
#include "t4_scene/protobuf/common.pb.h"
#include "t4_scene/protobuf/control_outputs.pb.h"
#include "t4_scene/protobuf/perception_output.pb.h"
#include "t4_scene/protobuf/planning_output.pb.h"
#include "t4_scene/protobuf/t4_scene.pb.h"
#include <stdexcept>
#include <string>
namespace t4scene::protobuf {
// Wire parsing only. Domain-specific requirements belong to the consumer.
template <typename Message> Message parse(const std::string &bytes) {
  Message message;
  if (!message.ParseFromString(bytes))
    throw std::invalid_argument("invalid protobuf bytes");
  return message;
}
template <typename Message> std::string serialize(const Message &message) {
  std::string bytes;
  if (!message.SerializeToString(&bytes))
    throw std::invalid_argument("cannot serialize protobuf message");
  return bytes;
}
} // namespace t4scene::protobuf
