#include "numeric.hpp"
#include "planar_pose.hpp"
#include <t4scene_ros/observations.hpp>
#include <t4scene_ros/time.hpp>

#include <cmath>
#include <stdexcept>
#include <t4_scene/scene_ops.hpp>

namespace t4scene::ros2 {
namespace {
void check_frames(std::string_view scene, std::string_view body) {
  scene = frame_name(scene);
  body = frame_name(body);
  if (scene.empty() || body.empty() || scene == body)
    throw std::invalid_argument(
        "Scene and body frames must be nonempty and distinct");
}
} // namespace

namespace observations {
using Vec = Eigen::Vector3d;
// The position block of a row-major 6x6 pose covariance, in the parent frame.
// Unknown when it is all zero (the usual way to publish "not estimated") or
// fails the SDK's rule for a stored covariance
// (scene_detail::covariance_fault), so that every covariance taken here can be
// exported: the pose of a message with an unusable covariance is still a pose.
std::optional<Eigen::Matrix3d>
read_position_covariance(const std::array<double, 36> &pose_covariance) {
  Eigen::Matrix<double, 3, 3, Eigen::RowMajor> c;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      c(i, j) = pose_covariance[6 * i + j];
  if (c.isZero(0) || scene_detail::covariance_fault(c.data()))
    return std::nullopt;
  return Eigen::Matrix3d(0.5 * (c + c.transpose())); // its symmetric part
}
std::pair<int64_t, Motion> read_motion(const nav_msgs::msg::Odometry &msg,
                                       std::string_view scene_frame,
                                       std::string_view body_frame) {
  const auto time = measurement_time(msg.header.stamp);
  if (frame_name(msg.header.frame_id) != frame_name(scene_frame) ||
      frame_name(msg.child_frame_id) != frame_name(body_frame))
    throw std::invalid_argument(
        "odometry parent or child frame differs from configured frames");
  const auto &p = msg.pose.pose;
  Eigen::Quaterniond q(p.orientation.w, p.orientation.x, p.orientation.y,
                       p.orientation.z);
  if (!q.coeffs().allFinite() || std::abs(q.norm() - 1) > 1e-3)
    throw std::invalid_argument("invalid odometry quaternion");
  q.normalize();
  auto vec = [](const auto &v) -> Vec { return {v.x, v.y, v.z}; };
  const auto &twist = msg.twist.twist;
  Motion value{vec(p.position), q, q * vec(twist.linear),
               q * vec(twist.angular)};
  if (!value.position.allFinite() || !value.velocity.allFinite() ||
      !value.angular.allFinite())
    throw std::invalid_argument("invalid odometry pose or twist");
  value.position_covariance = read_position_covariance(msg.pose.covariance);
  return {time, value};
}

MotionColumns::MotionColumns(EgoStatus &ego)
    : poses(ego.ego_pose_3d.emplace(std::vector<uint64_t>{4, 4})),
      velocities(ego.ego_velocity_3d.emplace(std::vector<uint64_t>{3})),
      angular_velocities(
          ego.angular_velocity_3d.emplace(std::vector<uint64_t>{3})),
      covariances(ego.position_covariance_3d) {}

MotionColumns::MotionColumns(EgoSequence &ego, size_t n)
    : poses(ego.poses_3d.emplace(std::vector<uint64_t>{n, 4, 4})),
      velocities(ego.velocities_3d.emplace(std::vector<uint64_t>{n, 3})),
      angular_velocities(
          ego.angular_velocities_3d.emplace(std::vector<uint64_t>{n, 3})),
      covariances(ego.position_covariances_3d) {}

void MotionColumns::write(size_t i, const Motion &value) {
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.linear() = value.rotation.toRotationMatrix();
  pose.translation() = value.position;
  for (size_t j = 0; j < 16; ++j)
    poses.set(i * 16 + j, pose.matrix()(j / 4, j % 4));
  for (size_t j = 0; j < 3; ++j) {
    velocities.set(i * 3 + j, value.velocity[j]);
    angular_velocities.set(i * 3 + j, value.angular[j]);
  }
  if (const auto &covariance = value.position_covariance) {
    if (!covariances) {
      auto shape = velocities.shape();
      shape.push_back(3);
      covariances.emplace(std::move(shape));
    }
    for (size_t j = 0; j < 9; ++j)
      covariances->set(i * 9 + j, (*covariance)(j / 3, j % 3));
  }
}

std::pair<int64_t, double>
read_steering(const autoware_vehicle_msgs::msg::SteeringReport &msg) {
  if (!std::isfinite(msg.steering_tire_angle))
    throw std::invalid_argument("invalid steering angle");
  return {measurement_time(msg.stamp), msg.steering_tire_angle};
}

std::pair<int64_t, Accel>
read_acceleration(const geometry_msgs::msg::AccelWithCovarianceStamped &m,
                  std::string_view scene_frame, std::string_view body_frame,
                  std::optional<AccelerationFrame> axes) {
  const auto time = measurement_time(m.header.stamp);
  if (!axes) {
    const auto frame = frame_name(m.header.frame_id);
    if (frame == frame_name(body_frame))
      axes = AccelerationFrame::Body;
    else if (frame == frame_name(scene_frame))
      axes = AccelerationFrame::Scene;
    else
      throw std::invalid_argument(
          "acceleration needs the configured Scene or body frame");
  }
  const auto &v = m.accel.accel.linear;
  Accel a{{v.x, v.y, v.z}, *axes};
  if (!a.vector.allFinite())
    throw std::invalid_argument("invalid acceleration");
  return {time, a};
}
} // namespace observations

namespace {
using Matrix = Eigen::Matrix3d;

template <class T>
const T &required(const std::optional<T> &value, const char *field) {
  if (!value)
    throw std::invalid_argument(std::string("missing ") + field);
  return *value;
}

Matrix scene_rotation(const EgoStatus &ego) {
  const auto &pose = required(ego.ego_pose_3d, "ego pose");
  scene_detail::shape(pose, {4, 4});
  scene_detail::check_pose(pose.data(), &pose, 0, true);
  Matrix rotation;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      rotation(i, j) = pose.at(4 * i + j);
  return rotation;
}

// Match the SDK's partial-vector projection. A missing component matters
// only if it contributes to an axis requested by the caller.
void write_vector(geometry_msgs::msg::Vector3 &target,
                  const Array<double> &source, const Matrix &rotation,
                  bool planar, bool angular = false) {
  scene_detail::shape(source, {3});
  auto component = [&](int i) {
    double value = 0;
    for (int j = 0; j < 3; ++j) {
      const double coefficient = rotation(i, j);
      if (source.masked(j) && std::abs(coefficient) <= 1e-12)
        continue;
      value += coefficient * source.at(j);
    }
    if (!std::isfinite(value))
      throw std::invalid_argument("non-finite ego motion");
    return value;
  };
  if (!planar || !angular) {
    target.x = component(0);
    target.y = component(1);
  }
  if (!planar || angular)
    target.z = component(2);
}
} // namespace

EgoStatus from_odometry(const nav_msgs::msg::Odometry &msg,
                        const std::string &scene_frame,
                        const std::string &body_frame) {
  check_frames(scene_frame, body_frame);
  const auto [time, motion] =
      observations::read_motion(msg, scene_frame, body_frame);
  EgoStatus ego;
  ego.odometry_timestamp_ns = time;
  observations::MotionColumns(ego).write(0, motion);
  return ego;
}

nav_msgs::msg::Odometry to_odometry(const EgoStatus &ego,
                                    std::optional<Pose2D> world_from_ego,
                                    const std::string &scene_frame,
                                    const std::string &body_frame) {
  check_frames(scene_frame, body_frame);
  nav_msgs::msg::Odometry msg;
  msg.header.frame_id = scene_frame;
  msg.child_frame_id = body_frame;
  msg.header.stamp =
      stamp(required(ego.odometry_timestamp_ns, "odometry timestamp"));
  const auto rotation = scene_rotation(ego);
  auto &pose = msg.pose.pose;
  if (world_from_ego) {
    write_planar_pose(pose, *world_from_ego);
  } else {
    const auto &source = *ego.ego_pose_3d;
    pose.position.x = source.at(3);
    pose.position.y = source.at(7);
    pose.position.z = source.at(11);
    const auto q = Eigen::Quaterniond(rotation).normalized();
    pose.orientation.x = q.x();
    pose.orientation.y = q.y();
    pose.orientation.z = q.z();
    pose.orientation.w = q.w();
    if (const auto &cov = ego.position_covariance_3d) {
      scene_detail::shape(*cov, {3, 3});
      scene_detail::check_covariance(cov->data(), *cov, 0);
      if (!cov->masked(0))
        for (size_t i = 0; i < 9; ++i)
          msg.pose.covariance[6 * (i / 3) + i % 3] = cov->at(i);
    }
  }
  write_vector(msg.twist.twist.linear,
               required(ego.ego_velocity_3d, "velocity"), rotation.transpose(),
               world_from_ego.has_value());
  write_vector(msg.twist.twist.angular,
               required(ego.angular_velocity_3d, "angular velocity"),
               rotation.transpose(), world_from_ego.has_value(), true);
  return msg;
}

EgoStatus
from_steering_report(const autoware_vehicle_msgs::msg::SteeringReport &msg) {
  const auto [time, angle] = observations::read_steering(msg);
  EgoStatus ego;
  ego.tire_steering_timestamp_ns = time;
  ego.tire_steering_angle = angle;
  return ego;
}

autoware_vehicle_msgs::msg::SteeringReport
to_steering_report(const EgoStatus &ego) {
  autoware_vehicle_msgs::msg::SteeringReport msg;
  msg.steering_tire_angle =
      checked_float(required(ego.tire_steering_angle, "tire steering angle"),
                    "tire steering angle");
  msg.stamp = stamp(
      required(ego.tire_steering_timestamp_ns, "tire steering timestamp"));
  return msg;
}

EgoStatus
from_acceleration(const geometry_msgs::msg::AccelWithCovarianceStamped &msg,
                  const std::optional<EgoStatus> &odometry,
                  const std::string &scene_frame,
                  const std::string &body_frame) {
  check_frames(scene_frame, body_frame);
  auto [time, accel] =
      observations::read_acceleration(msg, scene_frame, body_frame);
  if (accel.axes == AccelerationFrame::Body) {
    if (!odometry || odometry->odometry_timestamp_ns != time)
      throw std::invalid_argument(
          "body acceleration needs odometry aligned to its measurement time");
    accel.vector = scene_rotation(*odometry) * accel.vector;
    if (!accel.vector.allFinite())
      throw std::invalid_argument("non-finite Scene acceleration");
  }
  EgoStatus ego;
  ego.acceleration_timestamp_ns = time;
  ego.ego_acceleration_3d = Array<double>::from_values(
      {accel.vector.x(), accel.vector.y(), accel.vector.z()}, {3});
  return ego;
}

geometry_msgs::msg::AccelWithCovarianceStamped
to_acceleration(const EgoStatus &ego, bool planar, AccelerationFrame axes,
                const std::string &scene_frame, const std::string &body_frame) {
  check_frames(scene_frame, body_frame);
  geometry_msgs::msg::AccelWithCovarianceStamped msg;
  const auto time =
      required(ego.acceleration_timestamp_ns, "acceleration timestamp");
  msg.header.stamp = stamp(time);
  Matrix rotation = Matrix::Identity();
  if (axes == AccelerationFrame::Body) {
    msg.header.frame_id = body_frame;
    if (ego.odometry_timestamp_ns != time)
      throw std::invalid_argument(
          "body acceleration needs odometry aligned to its measurement time");
    rotation = scene_rotation(ego).transpose();
  } else {
    msg.header.frame_id = scene_frame;
  }
  write_vector(msg.accel.accel.linear,
               required(ego.ego_acceleration_3d, "acceleration"), rotation,
               planar);
  return msg;
}
} // namespace t4scene::ros2
