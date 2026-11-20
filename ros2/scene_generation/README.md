# Generate a T4Scene from ROS2 messages

`SceneBuilder` converts typed ROS2 messages or a rosbag2 recording into a
T4Scene. Use the [C++ guide](cpp/README.md) to build Scenes in a ROS2 node, or
the [Python guide](python/README.md) to generate windows and ranges from
recorded data. Both interfaces use the same C++ generator.

| Use case | Generation profile |
| --- | --- |
| Live planning, 36 history rows and the current row | [online.yaml](configs/online.yaml) |
| Training, 36 history rows, the current row and 80 future rows | [window.yaml](configs/window.yaml) |
| Whole recording or a bounded interval | [range.yaml](configs/range.yaml) |

Pass one YAML file to the C++ or Python builder. Each preset combines the time
grid, ROS topics, coordinate frames, visibility and resampling rules.
`grid.interval_ns` is the positive row spacing (100 ms in all three presets).
With `mode: window`, `history_steps` and `future_steps` count rows strictly
before and after the anchor. With `mode: range`, the bounds and reference
odometry determine the number of rows.

## Install on ROS2 Humble

From the repository root on Ubuntu 22.04, source Humble and install its
`nav_msgs`, `geometry_msgs`, `autoware_vehicle_msgs`, `autoware_perception_msgs`,
`autoware_planning_msgs`, `rclcpp`, `rosbag2_cpp`, rosbag storage
plugin and `ament_cmake_python` packages. Install the
[core C++ prerequisites](../../core/cpp/README.md#install-the-sdk), yaml-cpp,
Boost headers, Eigen3, pybind11 and Python development headers. Build with the same
Python interpreter used by ROS.

```bash
source /opt/ros/humble/setup.bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel && cmake --install build
export CMAKE_PREFIX_PATH="$PWD/install:$CMAKE_PREFIX_PATH"
cmake -S ros2/scene_generation -B build-generation \
  -DCMAKE_INSTALL_PREFIX="$PWD/install-ros" -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build-generation --parallel && cmake --install build-generation
export CMAKE_PREFIX_PATH="$PWD/install-ros:$CMAKE_PREFIX_PATH"
source install-ros/share/t4scene_scene_generation/local_setup.bash
```

## ROS2 inputs

| Input key | ROS message | Scene data |
| --- | --- | --- |
| `odometry` | `nav_msgs/msg/Odometry` | 3D pose and linear and angular velocities |
| `steering` | `autoware_vehicle_msgs/msg/SteeringReport` | Road-wheel angle |
| `indicator` | `autoware_vehicle_msgs/msg/TurnIndicatorsReport` | Turn-indicator state |
| `annotations` | `autoware_perception_msgs/msg/TrackedObjects` | Timestamped box, cylinder and polygon batches |
| `traffic_lights` | `autoware_perception_msgs/msg/TrafficLightGroupArray` | Signal group IDs and element observations |
| `route` | `autoware_planning_msgs/msg/LaneletRoute` | Timestamped lane alternatives, preferred lanes and the goal pose |
| `acceleration` | `geometry_msgs/msg/AccelWithCovarianceStamped` | Linear acceleration in Scene axes |

The lab's live config binds the first six inputs. The offline configs also
bind acceleration. To disable an optional input, remove its topic and
resampling rule.
Odometry provides the reference clock.

For boxes and cylinders, the builder stores width, length and height in
`dimensions` in object axes, in ROS y, x, z order. Cylinder width preserves
the reported y extent and is masked when that extent is nonfinite.
For tracked objects, the builder normalizes the reported quaternion when its
components are finite and its norm is within 0.001 of one. The
`orientation_availability` flag is ignored. An invalid quaternion leaves the
object's orientation, heading, Scene-axis velocity and acceleration masked.
A polygon's footprint is unavailable when its orientation cannot be used.
With a usable orientation, nonfinite velocity or acceleration masks the
affected motion field for that object. Other observations in the batch remain
available.
The first classification with the highest finite score supplies the category.
An empty list, a list without a finite score, or an unrecognized winning label
produces `UNKNOWN` and preserves the tracked object.

## Time grids and missing observations

In both modes, Scene row timestamps and all API time arguments use integer
nanoseconds. The builder reads measurement times from the ROS message
(`header.stamp` for odometry and `stamp` for steering). Ingestion also takes a
receipt time, which records when the message arrived. Bag replay uses the
recorder's receipt times.

`ingest()` returns false for an invalid observation and logs the topic,
receipt time and reason. The buffer retains previously accepted observations.
Bag input applies the same rule and skips unreadable message payloads.
Errors opening or reading the bag and incompatible topic types are reported
to the caller.

- A **window** contains exactly the configured history and future row counts
  plus the anchor row. The current row is at index `history_steps`. If the
  recording starts late, ends early, or has gaps, the grid stays intact.
  Values without eligible observations carry missing-data masks.
- A **range** starts at the first odometry measurement in the requested
  interval. The start is inclusive and the end is exclusive, and either can
  be omitted. Without an end bound the grid extends through the last
  odometry measurement if it falls on the grid. The interval must contain
  a reference measurement. The Scene has `current_index = 0`.
  Measurements outside the requested interval can support resampling near
  its edges.

The range and training presets use the same resampling rules. A range can
use measurements on either side of a row. To reconstruct the observations
available at a decision, build a window from the original messages at the
decision anchor.

## Configure observation timing and resampling

| Setting | Behavior |
| --- | --- |
| `decision_snapshot` | Past and current rows can use admitted samples measured at or before the anchor, including arrivals after the anchor that the decision has already seen. |
| `at_anchor` | Past and current rows additionally require receipt at or before the anchor. Receipt and measurement times must have comparable epochs. |
| `all_observations` | All loaded samples are eligible on either side of each row. Used by range generation and available for offline windows. |
| `received_monotonic` | Per input, accept strictly increasing measurement stamps in ingest order. `ingest` returns false on an older or duplicate stamp. |
| `sorted` | Keep out-of-order measurements. For duplicates, take the last eligible receipt time, breaking equal receipt times by ingest order. |

The online and training presets use the same measurement-time cutoff at the
anchor and the same resampling rules for their shared inputs. Training sorts
the recorded messages, so a late arrival measured at or before the anchor can
contribute to history. For example, with steering reports at 9.9 s and 10.1 s,
both presets use the 9.9 s report for a 10.0 s anchor. The training window
includes the 10.1 s report in its future rows.

A window with future rows can use loaded observations measured after the anchor
for those rows. An explicit `received_through_ns` caps receipt time for **every**
row, including future rows. Bag input uses the recorder's receipt times. Matching
an online decision requires the same message order and visibility at its input.

### Choose a resampling method

`previous` takes the latest measurement at or before the row within
`max_age_ns`. `nearest` takes the closest measurement within `max_delta_ns`
and chooses the earlier one in a tie. Both retain the measurement timestamp.

For continuous quantities, the three interpolation methods differ at the edges
of the visible observations. For a target row at **10.0 s**, suppose the anchor
cutoff has already been applied and the samples below are within the limits.

| Visible measurements | `interpolate` | `interpolate_or_hold` | `interpolate_or_hold_previous` |
| --- | --- | --- | --- |
| Exactly 10.0 s | Use 10.0 s | Use 10.0 s | Use 10.0 s |
| 9.9 s and 10.1 s | Interpolate | Interpolate | Interpolate |
| Only 9.9 s | Missing | Hold 9.9 s | Hold 9.9 s |
| Only 10.1 s | Missing | Hold 10.1 s | Missing |

All three presets use `interpolate_or_hold_previous` for odometry
and steering. The training and range presets also use it for acceleration.
Rows before the first visible measurement of each input stay missing. After
the last measurement, a row can carry its value for up to 200 ms.

An interpolated value carries the row timestamp. A held value carries its
original measurement timestamp. When observations bracket the row, **both**
distances to the row must satisfy `max_delta_ns`, and the distance between
observations must satisfy `max_interpolation_gap_ns` if set. If either check
fails, all three methods leave the row missing.

All limits are inclusive. Omitted limits are unbounded. Without eligible support,
the value and component timestamp are masked. If all inputs are missing the ego
row is unavailable. Consumers decide whether the available rows suffice for their task.

Odometry must use the configured Scene frame as its parent and the body frame
as its child. The generator stores the vehicle-to-Scene pose and rotates both
twist vectors from body to Scene coordinates. Interpolation is linear for
translation, twist and steering angle, and uses quaternion SLERP for orientation.
The caller supplies odometry already expressed in the configured frames.
Steering uses `autoware_vehicle_msgs/msg/SteeringReport.steering_tire_angle` in
radians. Acceleration in the Scene frame is used directly. For body-frame
acceleration the generator evaluates odometry at the acceleration measurement's
own time, rotates the vector, then resamples in Scene axes. A direct conversion
of body-frame acceleration requires previously ingested supporting odometry.

Tracked objects and route goals use the configured Scene frame. When Autoware
marks orientation unavailable or sign-ambiguous, the object retains its
position and dimensions. Heading, quaternion, rotated motion and any footprint
that requires the full orientation are marked missing. Object shapes
preserve track identity across batches. The Scene groups objects by shape. A
consumer that breaks equal-distance ties by original ROS traversal order must
retain that ordering alongside the converted batch. Known boxes use width, length, height.
The generator normalizes polygon rings to counterclockwise order and masks an
unusable footprint. Route segment primitives require explicit lane or area
types. Areas are skipped and the preferred lane must belong to the segment.
For untyped primitives, resolve their lane IDs against the map before conversion.
Callers own TF lookup for additional coordinate frames, static maps and sensor
payloads such as camera images and LiDAR.

## Verify a recording

The [standalone C++ consumer](cpp/tests/generator_test.cpp) and the
[Python tests](python/tests/test_generation.py) exercise installed packages.
To compare live-style ingest with bag replay on a six-topic recording, run
from the repository root after sourcing the installed generator.

```bash
.venv/bin/python ros2/scene_generation/python/tests/check_recording.py /path/to/bag
```

The check reads decoded messages in receipt order, compares decision windows
against a separately preloaded bag at the same receipt cutoffs, and validates a
full recording and an offline training window with the core structural checks.
