#pragma once

#include <cstring>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <stdexcept>
#include <string_view>

namespace t4scene::ros2::detail {
// Both Python bindings receive CDR bytes from rclpy. Borrow them until the
// copy into the rclcpp buffer, including the four-byte encapsulation header.
template <class Msg> Msg decode(std::string_view data) {
  if (data.size() < 4)
    throw std::invalid_argument("truncated CDR header");
  rclcpp::SerializedMessage buffer(data.size());
  auto &raw = buffer.get_rcl_serialized_message();
  std::memcpy(raw.buffer, data.data(), data.size());
  raw.buffer_length = data.size();
  Msg msg;
  rclcpp::Serialization<Msg>().deserialize_message(&buffer, &msg);
  return msg;
}
} // namespace t4scene::ros2::detail
