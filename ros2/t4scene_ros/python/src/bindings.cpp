#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <t4_scene/protobuf/scene.hpp>
#include <t4scene_ros/control.hpp>
#include <t4scene_ros/feedback.hpp>
#include <t4scene_ros/time.hpp>
#include <t4scene_ros/trajectory.hpp>

namespace py = pybind11;
namespace pb = t4scene::protobuf;
using namespace t4scene::ros2;
using autoware_vehicle_msgs::msg::SteeringReport;
using geometry_msgs::msg::AccelWithCovarianceStamped;
using nav_msgs::msg::Odometry;
using t4scene::Array;
using t4scene::EgoStatus;
using t4scene::Pose2D;

namespace {
template <class Msg> py::bytes encode(const Msg &msg) {
  rclcpp::SerializedMessage buffer;
  rclcpp::Serialization<Msg>().serialize_message(&msg, &buffer);
  const auto &raw = buffer.get_rcl_serialized_message();
  return py::bytes(reinterpret_cast<const char *>(raw.buffer),
                   raw.buffer_length);
}

template <class Msg> Msg decode(const std::string &data) {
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

template <class Proto> auto output(const std::string &data) {
  Proto message;
  if (!message.ParseFromString(data))
    throw std::invalid_argument("invalid T4Scene output protobuf");
  return pb::from_proto(message);
}

// EgoStatus is a single observation, with no standalone wire message.
// Preserve unknown components when crossing the NumPy boundary.
template <class T>
using Dense = py::array_t<T, py::array::c_style | py::array::forcecast>;

std::optional<Array<double>> array(const py::object &value) {
  if (value.is_none())
    return {};
  Dense<double> data(value);
  Array<double> result(
      std::vector<uint64_t>(data.shape(), data.shape() + data.ndim()));
  // Humble's pybind11 reads the old NumPy dtype layout in array::nbytes().
  // Dense<double> already guarantees native, contiguous doubles.
  std::memcpy(result.mutable_data(), data.data(),
              result.size() * sizeof(double));
  if (py::hasattr(value, "mask")) {
    Dense<uint8_t> mask(
        py::module_::import("numpy.ma").attr("getmaskarray")(value));
    result.set_mask(
        std::vector<uint8_t>(mask.data(), mask.data() + mask.size()));
  }
  return result;
}

template <class T> std::optional<T> scalar(const py::object &value) {
  if (value.is_none() ||
      (py::hasattr(value, "mask") && py::bool_(value.attr("mask"))))
    return {};
  return value.cast<T>();
}

EgoStatus ego(const py::object &value) {
  EgoStatus result;
  result.ego_pose_3d = array(value.attr("ego_pose_3d"));
  result.ego_velocity_3d = array(value.attr("ego_velocity_3d"));
  result.ego_acceleration_3d = array(value.attr("ego_acceleration_3d"));
  result.angular_velocity_3d = array(value.attr("angular_velocity_3d"));
  result.position_covariance_3d = array(value.attr("position_covariance_3d"));
  result.tire_steering_angle =
      scalar<double>(value.attr("tire_steering_angle"));
  result.odometry_timestamp_ns =
      scalar<int64_t>(value.attr("odometry_timestamp_ns"));
  result.acceleration_timestamp_ns =
      scalar<int64_t>(value.attr("acceleration_timestamp_ns"));
  result.tire_steering_timestamp_ns =
      scalar<int64_t>(value.attr("tire_steering_timestamp_ns"));
  return result;
}

py::dict fields(const EgoStatus &value) {
  py::dict result;
  // Decoded ROS vectors are dense. Omit unobserved fields.
  auto put = [&](const char *name, const std::optional<Array<double>> &field) {
    if (field)
      result[name] = py::array_t<double>(field->shape(), field->data());
  };
  put("ego_pose_3d", value.ego_pose_3d);
  put("ego_velocity_3d", value.ego_velocity_3d);
  put("ego_acceleration_3d", value.ego_acceleration_3d);
  put("angular_velocity_3d", value.angular_velocity_3d);
  put("position_covariance_3d", value.position_covariance_3d);
  result["odometry_timestamp_ns"] = value.odometry_timestamp_ns;
  result["acceleration_timestamp_ns"] = value.acceleration_timestamp_ns;
  result["tire_steering_timestamp_ns"] = value.tire_steering_timestamp_ns;
  result["tire_steering_angle"] = value.tire_steering_angle;
  return result;
}
} // namespace

PYBIND11_MODULE(_native, m) {
  m.def("stamp", [](int64_t ns) {
    const auto time = stamp(ns);
    return py::make_tuple(time.sec, time.nanosec);
  });
  // A Control contains only scalars. Pass them directly across the binding
  // and keep timestamp, float32 and presence semantics in the C++ converters.
  m.def("to_control", [](const py::object &value, const py::object &message) {
    const auto msg = to_control(
        {value.attr("timestamp_ns").cast<int64_t>(),
         value.attr("steering_tire_angle_rad").cast<double>(),
         value.attr("velocity_mps").cast<double>(),
         value.attr("acceleration_mps2").cast<std::optional<double>>(),
         value.attr("steering_tire_rotation_rate_radps")
             .cast<std::optional<double>>(),
         value.attr("jerk_mps3").cast<std::optional<double>>()});
    const auto lat = message.attr("lateral");
    const auto lon = message.attr("longitudinal");
    for (auto time :
         {message.attr("stamp"), lat.attr("stamp"), lon.attr("stamp")}) {
      time.attr("sec") = msg.stamp.sec;
      time.attr("nanosec") = msg.stamp.nanosec;
    }
    lat.attr("steering_tire_angle") = msg.lateral.steering_tire_angle;
    lat.attr("steering_tire_rotation_rate") =
        msg.lateral.steering_tire_rotation_rate;
    lat.attr("is_defined_steering_tire_rotation_rate") =
        msg.lateral.is_defined_steering_tire_rotation_rate;
    lon.attr("velocity") = msg.longitudinal.velocity;
    lon.attr("acceleration") = msg.longitudinal.acceleration;
    lon.attr("is_defined_acceleration") =
        msg.longitudinal.is_defined_acceleration;
    lon.attr("jerk") = msg.longitudinal.jerk;
    lon.attr("is_defined_jerk") = msg.longitudinal.is_defined_jerk;
  });
  m.def("from_control", [](const py::object &message) {
    autoware_control_msgs::msg::Control msg;
    const auto time = message.attr("stamp");
    const auto lat = message.attr("lateral");
    const auto lon = message.attr("longitudinal");
    msg.stamp.sec = time.attr("sec").cast<int32_t>();
    msg.stamp.nanosec = time.attr("nanosec").cast<uint32_t>();
    msg.lateral.steering_tire_angle =
        lat.attr("steering_tire_angle").cast<float>();
    msg.lateral.steering_tire_rotation_rate =
        lat.attr("steering_tire_rotation_rate").cast<float>();
    msg.lateral.is_defined_steering_tire_rotation_rate =
        lat.attr("is_defined_steering_tire_rotation_rate").cast<bool>();
    msg.longitudinal.velocity = lon.attr("velocity").cast<float>();
    msg.longitudinal.acceleration = lon.attr("acceleration").cast<float>();
    msg.longitudinal.is_defined_acceleration =
        lon.attr("is_defined_acceleration").cast<bool>();
    msg.longitudinal.jerk = lon.attr("jerk").cast<float>();
    msg.longitudinal.is_defined_jerk = lon.attr("is_defined_jerk").cast<bool>();
    const auto result = from_control(msg);
    return py::make_tuple(result.timestamp_ns, result.steering_tire_angle_rad,
                          result.velocity_mps, result.acceleration_mps2,
                          result.steering_tire_rotation_rate_radps,
                          result.jerk_mps3);
  });
  m.def("to_trajectory",
        [](const std::string &data, const Pose2D &anchor,
           const std::optional<std::array<double, 3>> &motion) {
          return encode(
              to_trajectory(output<pb::PlanningOutput>(data), anchor, motion));
        });
  m.def("from_trajectory", [](const std::string &data, const Pose2D &anchor) {
    auto plan = from_trajectory(
        decode<autoware_planning_msgs::msg::Trajectory>(data), anchor);
    return py::bytes(pb::to_proto(plan).SerializeAsString());
  });
  m.def("to_odometry",
        [](const py::object &value, const std::optional<Pose2D> &anchor,
           const std::string &scene, const std::string &body) {
          return encode(to_odometry(ego(value), anchor, scene, body));
        });
  m.def("from_odometry", [](const std::string &data, const std::string &scene,
                            const std::string &body) {
    return fields(from_odometry(decode<Odometry>(data), scene, body));
  });
  m.def("to_steering_report", [](const py::object &value) {
    return encode(to_steering_report(ego(value)));
  });
  m.def("from_steering_report", [](const std::string &data) {
    return fields(from_steering_report(decode<SteeringReport>(data)));
  });
  m.def("to_acceleration",
        [](const py::object &value, bool planar, bool in_body,
           const std::string &scene, const std::string &body) {
          const auto axes =
              in_body ? AccelerationFrame::Body : AccelerationFrame::Scene;
          return encode(to_acceleration(ego(value), planar, axes, scene, body));
        });
  m.def("from_acceleration",
        [](const std::string &data, const py::object &odometry,
           const std::string &scene, const std::string &body) {
          std::optional<EgoStatus> pose;
          if (!odometry.is_none())
            pose = ego(odometry);
          return fields(from_acceleration(
              decode<AccelWithCovarianceStamped>(data), pose, scene, body));
        });
  m.def("to_ego_feedback",
        [](const py::object &value, const Pose2D &anchor, int64_t ns) {
          auto [odom, tire, accel] = to_ego_feedback(ego(value), anchor, ns);
          return py::make_tuple(encode(odom), encode(tire), encode(accel));
        });
  m.def("from_ego_feedback", [](const std::string &odom,
                                const std::string &tire,
                                const std::string &accel) {
    return fields(from_ego_feedback(decode<Odometry>(odom),
                                    decode<SteeringReport>(tire),
                                    decode<AccelWithCovarianceStamped>(accel)));
  });
}
