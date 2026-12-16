#pragma once

#include <Eigen/Geometry>
#include <t4scene_ros/ego.hpp>
#include <t4scene_ros/frames.hpp>
#include <utility>

namespace t4scene::ros2::observations {
// The generator buffers these values for interpolation before allocating
// Scene columns. The single-message readers write directly to one EgoStatus.
// Position, velocity, angular velocity and covariance are in Scene axes.
// The rotation maps body vectors into the Scene.
struct Motion {
  Eigen::Vector3d position;
  Eigen::Quaterniond rotation;
  Eigen::Vector3d velocity, angular;
  std::optional<Eigen::Matrix3d> position_covariance{};
};

// Allocate the target's motion fields once. The first usable covariance
// creates its column, and the generator masks missing rows after selection.
struct MotionColumns {
  Array<double> &poses, &velocities, &angular_velocities;
  std::optional<Array<double>> &covariances;

  explicit MotionColumns(EgoStatus &);
  MotionColumns(EgoSequence &, size_t rows);
  void write(size_t row, const Motion &);
};

// The caller supplies the rotation at the measurement time before resampling.
struct Accel {
  Eigen::Vector3d vector;
  AccelerationFrame axes;
};

// Each reader returns the measurement timestamp in nanoseconds and the value.
// SceneBuilder supplies its configured frame labels and can specify
// acceleration axes independently. The standalone converters require distinct
// frame names.
std::pair<int64_t, Motion> read_motion(const nav_msgs::msg::Odometry &,
                                       std::string_view scene_frame,
                                       std::string_view body_frame);
std::pair<int64_t, double>
read_steering(const autoware_vehicle_msgs::msg::SteeringReport &);
std::pair<int64_t, Accel>
read_acceleration(const geometry_msgs::msg::AccelWithCovarianceStamped &,
                  std::string_view scene_frame, std::string_view body_frame,
                  std::optional<AccelerationFrame> axes = {});
} // namespace t4scene::ros2::observations
