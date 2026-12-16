# Generate a T4Scene from ROS2 messages

`t4scene_generation` provides `SceneBuilder` for building T4Scenes from typed
ROS2 messages or rosbag2 recordings. Use it to build a decision window in an
Autoware node, extract training windows, or read a time range for offline
evaluation.

For individual messages, [`t4scene_ros`](../t4scene_ros/README.md) converts
ego observations, trajectories and control commands in both directions.
`SceneBuilder` uses the same C++ decoders for odometry, steering and
acceleration. It also selects topics, buffers observations and resamples
them onto a Scene's time grid.

| Task | Guide | Starting preset |
| --- | --- | --- |
| Build a window in a ROS2 node | [C++ online usage](cpp/README.md#build-an-online-planning-window) | [online.yaml](configs/online.yaml) |
| Extract training samples from a bag | [Python window usage](python/README.md#generate-training-windows-from-a-bag) | [window.yaml](configs/window.yaml) |
| Build a Scene from all or part of a recording | [Python range usage](python/README.md#generate-a-whole-recording-or-a-range) | [range.yaml](configs/range.yaml) |

The [configuration guide](configs/README.md) explains how to bind topics,
choose frames, and decide which observations supply each row.

## Install on ROS2 Humble

In an Autoware workspace, [build with colcon](cpp/README.md#build-in-an-autoware-workspace).
For a direct CMake build on Ubuntu 22.04, install the
[C++ SDK prerequisites](../../t4scene/cpp/README.md#install-the-sdk), yaml-cpp,
Eigen3, pkg-config and libuuid development headers (`uuid-dev`).

- Install the Humble packages `ament_cmake`, `rclcpp`, `builtin_interfaces`,
  `geometry_msgs`, `nav_msgs`, `autoware_vehicle_msgs`, `autoware_control_msgs`,
  `autoware_planning_msgs` and `autoware_perception_msgs`.
- The generator links `rosbag2_cpp`, `rosbag2_storage` and `rosbag2_compression`
  even for live input. To read bags, also install the storage plugin for
  your recording format and the zstd plugin for compressed recordings.
- The Python bindings are enabled by default. Install `ament_cmake_python`,
  `rclpy`, pybind11 and Python development headers for the interpreter used by ROS.

From the repository root, install the SDK, message conversions and generator
in that order. Choose a prefix outside any colcon workspace.

```bash
source /opt/ros/humble/setup.bash
prefix="$HOME/.local/t4scene"
cmake -S t4scene -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build --parallel && cmake --install build
export CMAKE_PREFIX_PATH="$prefix:$CMAKE_PREFIX_PATH"
cmake -S ros2/t4scene_ros -B build-ros -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DPython3_EXECUTABLE=/usr/bin/python3 -DBUILD_TESTING=OFF
cmake --build build-ros --parallel && cmake --install build-ros
source "$prefix/share/t4scene_ros/local_setup.bash"
cmake -S ros2/t4scene_generation -B build-generation -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build build-generation --parallel && cmake --install build-generation
source "$prefix/share/t4scene_generation/local_setup.bash"
```

For a C++-only installation, add `-DT4SCENE_ROS_PYTHON=OFF` when configuring
`t4scene_ros` and `-DT4SCENE_GENERATION_PYTHON=OFF` when configuring
`t4scene_generation`. The SDK still uses Python to generate C++ headers.
For Python, also [install the standalone SDK](python/README.md#install-the-python-interface)
in the environment where you run the generator.

## Scene identity

Pass a scene ID or `SceneMetadata` to the builder when another run must reproduce
the same ID. For example, `builder.convert(msg, scene_id="drive-42/frame-17")`
in Python preserves that ID. Omitting the ID or passing an empty string assigns a
fresh random UUIDv4 on every successful build, including repeat builds of the
same input. The generator allocates it independently of Scene size and writes
the same ID to the Scene and any paired perception outputs.

## ROS2 inputs

Odometry supplies the reference clock and vehicle pose. Optional topics add
steering, turn indicators, acceleration, tracked objects, traffic lights, and
route data. Supply messages in the [configured frames](configs/README.md#choose-frames).
The caller supplies any additional frame transforms, static maps, and sensor
payloads such as camera images or LiDAR.

Most inputs align to the Scene grid by their message stamps. The presets
[select routes by receipt time](configs/README.md#select-the-active-route),
using the time passed to `ingest()` or stored by the recorder. Rows without
eligible observations remain on the grid with those fields marked missing.

For a tracked cylinder, the generator stores width, length and height in
metres. A nonfinite component is masked independently. Other dimensions,
the object identity and its valid position and orientation are preserved.
Tracked boxes still require finite dimensions, and polygons require a finite
height.

When `ingest()` rejects a malformed observation, it logs the topic, receipt
time, and reason and keeps previously accepted observations. The bag reader
also skips unreadable messages. It reports bag I/O errors and incompatible
topic types to the caller.

The live builder serializes access to its observation buffers. The caller
supplies subscriptions and QoS. When a publisher uses transient-local
durability for the route, request compatible QoS to receive the retained
route on a late subscription.

`open_bag()` retains the accepted observations from the configured topics
in memory. File-compressed recordings also need temporary disk space for the
decompressed files. On Linux this staging uses `TMPDIR` when set, and is
removed when the read completes.

## Verify a recording

The [standalone C++ consumer](cpp/tests/generator_test.cpp) and the
[Python tests](python/tests/test_generation.py) exercise installed packages.
To compare live-style ingest with replay of an uncompressed recording, run
the recording check from the repository root in the
[installed Python environment](python/README.md#install-the-python-interface).
Install `rosbag2_py` and use a bag containing the odometry topic from the
online preset.

```bash
.venv/bin/python ros2/t4scene_generation/python/tests/check_recording.py /path/to/bag
```

The check compares live-style and replayed decision windows at the same
anchors and receipt cutoffs. It also validates a training window and a
full-range Scene.
