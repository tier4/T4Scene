# Build Scenes in C++

Include `<t4scene_generation/generator.hpp>` to use
`t4scene::ros2::generation::SceneBuilder`.
The builder returns an owning `t4scene::T4Scene` that you can pass directly
to a C++ tensor adapter.

## Build in an Autoware workspace

Add T4Scene to your `.repos` file and set `version` to the release commit you
want to build.

```yaml
repositories:
  deps/t4scene:
    type: git
    url: https://github.com/tier4/T4Scene.git
    version: <t4scene-commit-sha>
```

From the workspace root, source your ROS environment and run the following.
Use your workspace's manifest in place of `workspace.repos`. This builds the
generator with its C++ interface.

```bash
vcs import src < workspace.repos
rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
colcon build --symlink-install --packages-up-to t4scene_generation \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DT4SCENE_GENERATION_PYTHON=OFF
source install/setup.bash
```

Add `<depend>t4scene_generation</depend>` to your node's `package.xml`
and link the target below. When you select your node for a build, `colcon`
builds the plain CMake `t4scene` package, then the generator and your node.

## Link the generator

[Install the ROS2 generator](../README.md#install-on-ros2-humble) and put its
install prefix on `CMAKE_PREFIX_PATH`. For a C++-only installation, configure
the generator with `-DT4SCENE_GENERATION_PYTHON=OFF`.

```cmake
find_package(t4scene_generation CONFIG REQUIRED)
target_link_libraries(my_planner PRIVATE t4scene::ros2::generation)
```

On Linux, the target links `libt4scene_ros2_generation.so`. In the examples,
`configs_dir` is the installed package's `share/t4scene_generation/configs`
directory.

## Build an online planning window

Keep one builder as a member of the node. Use its `topic(component)` to
look up the configured subscription name, for example `topic("odometry")`.
An unconfigured input returns an empty topic name. An unknown component name
raises `std::invalid_argument`.
See the [supported ROS inputs](../configs/README.md#ros2-inputs) for the message types.

```cpp
#include <t4scene_generation/generator.hpp>

using t4scene::ros2::generation::SceneBuilder;

// At node initialization
SceneBuilder builder(configs_dir / "online.yaml");

// In the respective subscription callbacks
builder.ingest(odometry_msg, odometry_received_ns);
builder.ingest(steering_msg, steering_received_ns);
builder.ingest(route_msg, route_received_ns);

// In the timer callback, after accepting at least one odometry message
auto scene = builder.build_window(
    latest_odometry_ns, {"decision-42"}, decision_time_ns);
```

Pass the callback receipt time in nanoseconds to `ingest()`. Its return value
indicates whether the builder accepted the message. The online preset rejects
older and duplicate measurement timestamps for periodic observations.
Messages for unconfigured inputs also return `false`.

Use the latest accepted odometry stamp as the anchor and the timer's clock as
the receipt cutoff. If the timer fires at 10.05 s and the latest odometry was
measured at 10.0 s, a route received between those times is visible in the
current row. Use `build_window_with_route()` when you need the selected
original ROS route alongside its Scene. Omitting the cutoff selects routes
through the row time. The online grid has 36 history rows and one current row.
History without sufficient observations stays masked.

Each build reuses the buffered observations and returns an independent Scene.
For a long-running node, periodically call `discard_before(measurement_ns)`.
Subtract `window_retention_ns()` from the latest odometry stamp to keep the
window history and its configured bounded sampling support. The online preset
needs 4.6 s, including 3.6 s of history and 1 s of tracked-object lookback.
Keep more history if you need older measurements for an unbounded rule.
The persistent route can carry across the cutoff. Call `reset()` when
switching recordings or when the clock restarts. The monotonic timestamp
policy emits a rate-limited warning when it rejects odometry at or below the
last accepted stamp, or before the discard cutoff. The builder retains its
current clock epoch until the caller resets it.

## Load a rosbag

`t4scene::ros2::generation::open_bag(bag_path, config_path)` returns a populated
`std::unique_ptr<SceneBuilder>`. Use the window preset for training windows or
the range preset for recordings. Here `bag_path` is the path to a rosbag2
recording.

```cpp
auto training = t4scene::ros2::generation::open_bag(bag_path, configs_dir / "window.yaml");
for (const auto anchor_ns : training->window_anchors(500'000'000)) {
  auto sample = training->build_window(
      anchor_ns, {"drive-01-" + std::to_string(anchor_ns), "drive-01"});
  // Pass the sample to a training adapter or dataset writer.
}

auto recording = t4scene::ros2::generation::open_bag(bag_path, configs_dir / "range.yaml");
auto whole = recording->build_range({"drive-01"});
```

Pass start and end nanoseconds after the metadata in `build_range()` for a
[bounded interval](../configs/README.md#range).
`window_anchors(500'000'000)` requests anchors every 500 ms and matches them
to odometry measurements. Each window still uses the 100 ms Scene grid.

For decision replay, load the bag with `online.yaml`. Pass the original
anchor and the inclusive receipt cutoff as the first and third arguments
to `build_window()`, for example
`replay->build_window(anchor_ns, {"decision-42"}, received_through_ns)`.

## Convert a single observation

If the caller already manages an irregular per-topic history, use
`builder.convert(tracked_objects_msg)` to get a one-row Scene at that
message's measurement time. The conversion leaves the message buffer
untouched. Use `ingest()` for observations that should participate in a
later build.

See the [public header](include/t4scene_generation/generator.hpp) and the
[installed-package example](tests/generator_test.cpp) for more calls.
