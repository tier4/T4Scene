# Convert T4Scene records and ROS 2 messages

Use `t4scene_ros` to convert one observation, plan or command without starting
a node. C++ and Python use the same converters. The
[generation package](../t4scene_generation/README.md) uses the same C++ readers
for ego measurements and adds topic selection, buffering, interpolation, bag
reading and Scene assembly. The standalone SDK has no ROS dependency.

| T4Scene record | ROS 2 message | Write a message | Read a message |
| --- | --- | --- | --- |
| `EgoStatus` | `nav_msgs/Odometry` | `to_odometry` | `from_odometry` |
| `EgoStatus` | `autoware_vehicle_msgs/SteeringReport` | `to_steering_report` | `from_steering_report` |
| `EgoStatus` | `geometry_msgs/AccelWithCovarianceStamped` | `to_acceleration` | `from_acceleration` |
| `PlanningOutput` | `autoware_planning_msgs/Trajectory` | `to_trajectory` | `from_trajectory` |
| `ControlOutput` | `autoware_control_msgs/Control` | `to_control` | `from_control` |

## Build and use

The conversion library needs T4Scene SDK 1.1 or later for control commands
and trajectory targets. Install the [C++ SDK prerequisites](../../t4scene/cpp/README.md#install-the-sdk),
Eigen3, ament, `builtin_interfaces` and the message packages above. Python
bindings also use `ament_cmake_python`, pybind11, Python development headers,
`rclcpp` and `rclpy`. For tests on Ubuntu 22.04, install `python3-venv` and
`ros-humble-ament-cmake-pytest`.

Run these commands from the repository root. Keep ROS build tools on the
system Python and install the matching SDK wheel and pytest in a virtual
environment. `T4SCENE_ROS_TEST_PYTHON` selects the interpreter for the
registered Python test and defaults to the build interpreter.

```bash
source /opt/ros/humble/setup.bash
/usr/bin/python3 -m venv .venv
.venv/bin/pip install . pytest
colcon build --base-paths . --packages-up-to t4scene_ros \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3 \
    -DT4SCENE_ROS_TEST_PYTHON="$PWD/.venv/bin/python"
source install/local_setup.bash
colcon test --packages-select t4scene_ros --return-code-on-test-failure
colcon test-result --verbose
```

To run just the Python tests, disable automatic loading of unrelated ROS
pytest plugins, as the registered test does.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest ros2/t4scene_ros/test
```

C++ applications add `<depend>t4scene_ros</depend>` to their manifest and
link the exported target. Add `-DT4SCENE_ROS_PYTHON=OFF` to the CMake
arguments for a C++-only build.

```cmake
find_package(t4scene_ros CONFIG REQUIRED)
target_link_libraries(my_node PRIVATE t4scene::ros2::conversions)
```

The functions live in `t4scene::ros2`. Include
[`ego.hpp`](cpp/include/t4scene_ros/ego.hpp),
[`feedback.hpp`](cpp/include/t4scene_ros/feedback.hpp),
[`trajectory.hpp`](cpp/include/t4scene_ros/trajectory.hpp) or
[`control.hpp`](cpp/include/t4scene_ros/control.hpp).
See the [installed C++ examples](cpp/tests) and
[Python examples](test/test_messages.py).

## Ego measurements

Each reader returns a partial `EgoStatus` with the message's own measurement
time. The default frames are `map` for the Scene and `base_link` for the body.
Supply distinct `scene_frame` and `body_frame` names when using other frames.
The caller provides any transforms between different maps or body frames.

```python
from t4scene_ros import from_acceleration, from_odometry, from_steering_report

pose = from_odometry(odom_msg)
tire = from_steering_report(steering_msg)
acceleration = from_acceleration(accel_msg, pose)
```

- Odometry carries a 3D pose and body-axis twist. The reader rotates linear
  and angular velocity into Scene axes. It keeps the 3×3 position block of
  the pose covariance when usable. An all-zero or invalid block means unknown.
  Other covariance entries have no corresponding ego fields.
- Steering reports carry the measured tire angle. Steering wheel angle,
  planned tire angle and commanded tire angle are separate quantities.
- Body-axis linear acceleration needs a pose at the same timestamp in either
  direction. Scene-axis input can be read independently. For Scene-axis
  output, use `in_body_frame=False` in Python or `AccelerationFrame::Scene`
  in C++. Angular acceleration and acceleration covariance are omitted.

For a planar follower, use the combined helpers on simultaneous measurements.

```python
from t4scene_ros import from_ego_feedback, to_ego_feedback

odom, tire, accel = to_ego_feedback(ego, current_map_pose, decision_ns)
observed = from_ego_feedback(odom, tire, accel)
```

`current_map_pose` is the current `(x_m, y_m, yaw_rad)`. The writer uses this
pose for odometry and the original ego orientation for body-axis motion.
It sends planar velocity, yaw rate and planar acceleration. Height, roll,
pitch, covariance and remaining motion components take ROS defaults. A reader
cannot distinguish those zeros from measurements. Use the individual 3D
writers when those fields matter. Missing required components raise an error.
See the [round trip through SceneBuilder](../tests/test_feedback_roundtrip.py).

## Plans and commands

```python
from t4scene_ros import from_control, from_trajectory, to_control, to_trajectory

reference = to_trajectory(selected_plan, plan_time_map_pose)
candidate = from_trajectory(reference, plan_time_map_pose)
command = from_control(control_msg)
outgoing = to_control(command)
```

Both trajectory directions require the map pose at the **original planning
time**, even when a later controller tick uses the same plan. The caller
selects one candidate and supplies longitudinal velocity, acceleration and
front wheel angle for every point. Optional `initial_motion=(v, a, angle)`
adds the current point at time zero.

The reader accepts a planar trajectory in `map` with a positive uniform
interval and at least one future point. A time-zero pose must match the
anchor and is discarded along with its initial motion. The reader rejects
irregular sampling. Resample explicitly before conversion if needed. It
returns one candidate with yaw wrapped to a principal angle. Scores, turn
indicators, height, lateral velocity, heading rate and rear wheel angle
do not round-trip.

T4Scene acceleration is forward-positive. Autoware trajectory acceleration
tracks change in absolute speed, so both directions reverse its sign at
negative longitudinal velocity and keep it at zero or positive velocity.
Control acceleration stays forward-positive.

`from_control` reads the top-level decision stamp and presence flags.
`to_control` writes the decision stamp to the top-level, lateral and
longitudinal stamps. Separate axis stamps and scheduled execution times
are omitted. Optional targets distinguish absence from an explicit zero.
ROS float32 fields round to their supported precision and reject overflow.
Python passes command scalars directly to the C++ converters. Neither direction
requires a Protobuf or ROS serialization step for a single command.
