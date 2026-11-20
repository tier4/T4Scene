# Generate a T4Scene from ROS2 messages

`SceneBuilder` turns typed ROS2 messages or a rosbag2 recording into a
T4Scene on a regular time grid. Use the same generator to build a decision
window in an Autoware node, extract training windows, or read a time range
for offline evaluation. The Python bindings use the same C++ generator.

| Task | Guide | Starting preset |
| --- | --- | --- |
| Build a window in a ROS2 node | [C++ online usage](cpp/README.md#build-an-online-planning-window) | [online.yaml](configs/online.yaml) |
| Extract training samples from a bag | [Python window usage](python/README.md#generate-training-windows-from-a-bag) | [window.yaml](configs/window.yaml) |
| Build a Scene from all or part of a recording | [Python range usage](python/README.md#generate-a-whole-recording-or-a-range) | [range.yaml](configs/range.yaml) |

The [configuration guide](configs/README.md) explains how to bind topics,
choose frames, and control which observations contribute to each row.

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
cmake -S core -B build -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build --parallel && cmake --install build
export CMAKE_PREFIX_PATH="$PWD/install:$CMAKE_PREFIX_PATH"
cmake -S ros2/scene_generation -B build-generation \
  -DCMAKE_INSTALL_PREFIX="$PWD/install-ros" -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build-generation --parallel && cmake --install build-generation
export CMAKE_PREFIX_PATH="$PWD/install-ros:$CMAKE_PREFIX_PATH"
source install-ros/share/t4scene_scene_generation/local_setup.bash
```

For a source checkout inside an Autoware workspace, see
[building with colcon](cpp/README.md#build-in-an-autoware-workspace).

## ROS2 inputs

Odometry supplies the reference clock and vehicle pose. Optional topics add
steering, turn indicators, acceleration, tracked objects, traffic lights, and
route data. Supply messages in the [configured frames](configs/README.md#choose-frames).
The caller supplies any additional frame transforms, static maps, and sensor
payloads such as camera images or LiDAR.

Pass the receipt time in integer nanoseconds to `ingest()`. The builder reads
the measurement time from the message and uses it to align observations to
the Scene grid. Bag replay uses the recorder's receipt times. Values without
eligible observations are marked missing while the grid stays intact.

When `ingest()` rejects a malformed observation, it logs the topic, receipt
time, and reason and keeps previously accepted observations. The bag reader
also skips unreadable messages. It reports bag I/O errors and incompatible
topic types to the caller.

## Verify a recording

The [standalone C++ consumer](cpp/tests/generator_test.cpp) and the
[Python tests](python/tests/test_generation.py) exercise installed packages.
To compare live-style ingest with bag replay on a six-topic recording, run
from the repository root after sourcing the installed generator.

```bash
.venv/bin/python ros2/scene_generation/python/tests/check_recording.py /path/to/bag
```

The check compares decision windows at the same receipt cutoffs and validates
an offline training window and a full recording with the SDK's structural checks.
