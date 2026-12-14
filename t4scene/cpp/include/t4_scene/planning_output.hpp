#pragma once
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <t4_scene/array.hpp>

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

} // namespace plan_detail

struct PlanningOutput {
  int64_t timestamp_ns{};
  int64_t interval_ns{};
  Array<double> poses{};
  std::optional<Array<double>> scores{};
  std::optional<int64_t> turn_indicator{};
  std::optional<Array<double>> longitudinal_velocity_mps{};
  std::optional<Array<double>> acceleration_mps2{};
  std::optional<Array<double>> front_wheel_angle_rad{};
  Array<int64_t> timestamps_ns() const {
    validate_time_grid();
    Array<int64_t> times({poses.shape()[1]});
    // Unsigned arithmetic: the offset can exceed int64 while the sum fits.
    for (std::size_t n = 0; n < times.size(); ++n)
      times.mutable_data()[n] = int64_t(
          uint64_t(timestamp_ns) + uint64_t(n + 1) * uint64_t(interval_ns));
    return times;
  }
  void validate() const {
    using namespace plan_detail;
    validate_time_grid();
    known_finite(poses, "plan poses must be known and finite");
    if (scores) {
      require(scores->shape() == std::vector<uint64_t>{poses.shape()[0]},
              "plan scores must have one value per candidate");
      known_finite(*scores, "plan scores must be known and finite");
    }
    for (const auto *motion : {&longitudinal_velocity_mps, &acceleration_mps2,
                               &front_wheel_angle_rad}) {
      if (*motion) {
        const auto &values = **motion;
        require(values.shape() ==
                    std::vector<uint64_t>{poses.shape()[0], poses.shape()[1]},
                "plan motion must have one value per candidate and pose");
        known_finite(values, "plan motion must be known and finite");
      }
    }
    require(!turn_indicator || (*turn_indicator >= 0 && *turn_indicator <= 4),
            "plan turn_indicator must be a public indicator value");
  }

private:
  void validate_time_grid() const {
    using namespace plan_detail;
    require(interval_ns > 0, "plan interval_ns must be positive");
    const auto &shape = poses.shape();
    require(shape.size() == 3 && shape[0] > 0 && shape[1] > 0 && shape[2] == 3,
            "plan poses must have shape [K,N,3] with K >= 1 and N >= 1");
    const auto limit = std::numeric_limits<int64_t>::max();
    // limit - timestamp_ns, which can exceed int64 for a negative anchor.
    const uint64_t headroom = uint64_t(limit) - uint64_t(timestamp_ns);
    require(shape[1] <= headroom / uint64_t(interval_ns),
            "plan pose times must fit in int64");
  }
};
} // namespace t4scene
