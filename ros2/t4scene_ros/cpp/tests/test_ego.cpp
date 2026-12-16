#include <cmath>
#include <stdexcept>
#include <t4scene_ros/ego.hpp>

namespace {
void check(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}
template <class F> void rejects(F convert, const char *why) {
  try {
    convert();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error(why);
}
} // namespace

int main() {
  using namespace t4scene::ros2;
  nav_msgs::msg::Odometry odom;
  odom.header.frame_id = "map";
  odom.child_frame_id = "base_link";
  odom.header.stamp.sec = 12;
  odom.header.stamp.nanosec = 345;
  odom.pose.pose.position.z = 2;
  odom.pose.pose.orientation.x = odom.pose.pose.orientation.w = std::sqrt(0.5);
  odom.twist.twist.linear.y = -3;
  odom.twist.twist.angular.z = 0.5;
  odom.pose.covariance[0] = 0.25;
  odom.pose.covariance[7] = 0.03;
  odom.pose.covariance[14] = 0.1;
  auto ego = from_odometry(odom);
  check(ego.odometry_timestamp_ns == 12000000345LL, "odometry clock");
  check(std::abs(ego.ego_velocity_3d->at(2) + 3) < 1e-10, "Scene velocity");
  check(std::abs(ego.angular_velocity_3d->at(1) + 0.5) < 1e-10,
        "Scene angular velocity");
  const auto back = to_odometry(ego);
  check(back.header == odom.header &&
            back.child_frame_id == odom.child_frame_id,
        "odometry frames and stamp");
  check(back.pose.pose.position.z == 2 &&
            back.pose.covariance == odom.pose.covariance,
        "height and position covariance");
  check(std::abs(back.twist.twist.linear.y + 3) < 1e-10 &&
            std::abs(back.twist.twist.angular.z - 0.5) < 1e-10,
        "body twist");

  geometry_msgs::msg::AccelWithCovarianceStamped accel;
  accel.header.stamp = odom.header.stamp;
  accel.header.frame_id = "base_link";
  accel.accel.accel.linear.z = 4;
  const auto measured = from_acceleration(accel, ego);
  check(std::abs(measured.ego_acceleration_3d->at(1) + 4) < 1e-10,
        "Scene acceleration");
  ego.ego_acceleration_3d = measured.ego_acceleration_3d;
  ego.acceleration_timestamp_ns = measured.acceleration_timestamp_ns;
  const auto body = to_acceleration(ego);
  check(body.header == accel.header &&
            std::abs(body.accel.accel.linear.z - 4) < 1e-10,
        "body acceleration");
  const auto scene = to_acceleration(measured, false, AccelerationFrame::Scene);
  check(scene.header.frame_id == "map", "Scene acceleration header");
  check(std::abs(from_acceleration(scene).ego_acceleration_3d->at(1) + 4) <
            1e-10,
        "Scene acceleration without odometry");
  const auto renamed =
      to_acceleration(ego, false, AccelerationFrame::Body, "odom", "vehicle");
  check(renamed.header.frame_id == "vehicle" &&
            std::abs(from_acceleration(renamed, ego, "odom", "vehicle")
                         .ego_acceleration_3d->at(1) +
                     4) < 1e-10,
        "configured body frame");

  rejects([&] { from_acceleration(accel); }, "body acceleration without pose");
  ++accel.header.stamp.nanosec;
  rejects([&] { from_acceleration(accel, ego); },
          "unaligned body acceleration");
  ego.ego_velocity_3d->set_mask({0, 1, 0});
  rejects([&] { to_odometry(ego); }, "missing body velocity");
  rejects([&] { from_odometry(odom, "odom"); }, "mismatched odometry parent");

  autoware_vehicle_msgs::msg::SteeringReport steering;
  steering.stamp = odom.header.stamp;
  steering.steering_tire_angle = -0.35F;
  check(to_steering_report(from_steering_report(steering)) == steering,
        "measured tire angle and stamp");
}
