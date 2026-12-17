#pragma once
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace t4scene {

struct ControlOutput {
  int64_t timestamp_ns{};
  double steering_tire_angle_rad{};
  double velocity_mps{};
  std::optional<double> acceleration_mps2{};
  std::optional<double> steering_tire_rotation_rate_radps{};
  std::optional<double> jerk_mps3{};

  void validate() const {
    if (!std::isfinite(steering_tire_angle_rad) || !std::isfinite(velocity_mps) ||
        (acceleration_mps2 && !std::isfinite(*acceleration_mps2)) ||
        (steering_tire_rotation_rate_radps &&
         !std::isfinite(*steering_tire_rotation_rate_radps)) ||
        (jerk_mps3 && !std::isfinite(*jerk_mps3)))
      throw std::invalid_argument("control targets must be finite");
  }
};

} // namespace t4scene
