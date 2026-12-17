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
Use your workspace's manifest in place of `workspace.repos`. Colcon builds
`t4scene`, then `t4scene_ros`, then `t4scene_generation`. The two flags below
disable the Python bindings for both ROS packages.

```bash
vcs import src < workspace.repos
rosdep install --from-paths src --ignore-src --rosdistro "$ROS_DISTRO" -y
colcon build --symlink-install --packages-up-to t4scene_generation \
  --cmake-args -DCMAKE_BUILD_TYPE=Release \
    -DT4SCENE_ROS_PYTHON=OFF -DT4SCENE_GENERATION_PYTHON=OFF
source install/setup.bash
```

Add `<depend>t4scene_generation</depend>` to your node's `package.xml`
and link the target below. For individual message conversions, depend on
[`t4scene_ros`](../../t4scene_ros/README.md) directly and link
`t4scene::ros2::conversions`. That package builds without rosbag2.

## Link the generator

Source the workspace above or follow the
[CMake installation guide](../README.md#install-on-ros2-humble) and put
the install prefix on `CMAKE_PREFIX_PATH`.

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

Pass the callback's receipt time in nanoseconds to `ingest()`. Update
`latest_odometry_ns` only when the builder accepts a new odometry message.
In the timer callback, use the latest accepted odometry stamp to place the
window. Read the decision time from the same clock used for message receipts
and pass it as the receipt cutoff. When
[selecting routes by receipt time](../configs/README.md#select-the-active-route),
the odometry stamp and the cutoff must share a time base.

```cpp
#include <t4scene_generation/generator.hpp>

using t4scene::ros2::generation::SceneBuilder;

// At node initialization
SceneBuilder builder(configs_dir / "online.yaml");
const auto retention_ns = builder.window_retention_ns();

// In the respective subscription callbacks
builder.ingest(odometry_msg, odometry_received_ns);
builder.ingest(steering_msg, steering_received_ns);
builder.ingest(route_msg, route_received_ns);

// In the timer callback, after accepting at least one odometry message
builder.discard_before(latest_odometry_ns - retention_ns);
auto scene = builder.build_window(
    latest_odometry_ns, {"decision-42"}, decision_time_ns);
```

`ingest()` returns `true` for an accepted message. The online preset rejects
older or duplicate measurement stamps for periodic inputs except traffic
lights. Each build returns an independent Scene. If your planner also needs
the original ROS route, use `build_window_with_route()` with the same
arguments. Its result contains `scene` and `active_route`, the source ROS
message for the current row. `active_route` is null if no route was selected.

When a tracked-object message repeats an ID, `ingest()` collapses equal entries.
For conflicting entries it chooses the one nearest in raw XY to the latest
earlier observation of the ID available at receipt time. Both positions come
from the original ROS messages, before box expansion. The reference must still be
buffered and within the configured annotation age limit, when set. A missing
reference or an equal-distance conflict omits the ID for this message. The
other objects and the message timestamp remain available to the window.
`open_bag()` uses the same ingestion rule.

### Keep enough history

`window_retention_ns()` adds the history span to the largest bounded
sampling lookback. At 100 ms per step, the online preset needs 3.6 s of
history plus 1 s for tracked objects. Use that duration to set the cutoff
for `discard_before()`. A persistent route carries across the cutoff.

For a custom profile, keep extra history if you rely on an unbounded rule or
need exact results with `interpolate_or_hold`. With that method, removing
an older out-of-limit sample can turn a rejected pair into a hold of the
newer sample. For replay of an earlier decision, use the unpruned recording.
Call `reset()` before reusing a live builder after the clock restarts.

## Load a rosbag

`t4scene::ros2::generation::open_bag(bag_path, config_path)` returns a populated
`std::unique_ptr<SceneBuilder>`. Use the window preset for training windows or
the range preset for recordings. Here `bag_path` is the path to a rosbag2
recording.

```cpp
auto training = t4scene::ros2::generation::open_bag(bag_path, configs_dir / "window.yaml");
for (const auto anchor_ns : training->window_anchors(500'000'000)) {
  auto sample = training->build_recorded_window(
      anchor_ns, {"drive-01-" + std::to_string(anchor_ns), "drive-01"});
  // Pass the sample to a training adapter or dataset writer.
}

auto recording = t4scene::ros2::generation::open_bag(bag_path, configs_dir / "range.yaml");
auto whole = recording->build_range({"drive-01"});
```

For a bag recorded on a different clock, use
`open_bag(bag_path, config_path, {}, clock_offset_ns)`. The third argument
is the optional box expansion map. The offset is bag time minus Scene time
in nanoseconds. The reader subtracts it from measurement stamps and receipts
before ingestion, including the header of the returned `active_route`.
Supply subsequent messages, anchors and cutoffs on the Scene clock.
Opening fails if a shifted stamp falls outside ROS Time or a shifted receipt
falls outside signed 64-bit nanoseconds. The default offset is zero.

Pass start and end nanoseconds after the metadata in `build_range()` for a
[bounded interval](../configs/README.md#range).
`window_anchors(500'000'000)` requests anchors every 500 ms and matches them
to odometry measurements. Each window still uses the 100 ms Scene grid.

For decision replay, load the bag with `online.yaml`. Pass the anchor and
inclusive receipt cutoff on the Scene clock as the first and third arguments
to `build_window()`, for example
`replay->build_window(anchor_ns, {"decision-42"}, received_through_ns)`.
This cutoff applies to every row. Use `build_window_with_route()` if you also
need the selected ROS route message with its stamp on the Scene clock.

`build_recorded_window()` applies its cutoff only to history and current
rows. Pass the decision time on the Scene clock as the third argument when known.
Otherwise the anchor must match an odometry measurement exactly. In `sorted`
mode, if that measurement has multiple receipts, the cutoff is the latest
receipt, so corrections can be included. This fallback models a decision at
odometry receipt rather than the first decision at that anchor. Future rows
are sampled from the full recording. Regenerating a dataset with this cutoff
can change inputs that previously included late arrivals.

Use `build_recorded_window_with_route()` to also get the selected ROS message
in `active_route` for the current row. It uses the same input cutoff and still
resamples future rows from the full recording.

### Inspect recording coverage before sampling

`observation_timestamps_ns(component)` returns the sorted, unique times of
accepted observations, without resampling. A receipt-ordered route reports
receipt times. Dataset exporters can use these timelines to avoid windows
that cross a gap in a required topic. `odometry_positions()` returns the XYZ
positions corresponding to the odometry timeline in the configured Scene
frame. Use them to screen a bag by traveled distance without building a
resampled Scene.

## Convert a single observation

If the caller already manages an irregular per-topic history, use
`builder.convert(tracked_objects_msg)` to get a one-row Scene at that
message's measurement time. Pass a caller-assigned ID with
`builder.convert(tracked_objects_msg, {"drive-42/frame-17"})`, or omit it to get
a fresh UUIDv4. Single-message conversions collapse exact copies of a tracked
object and throw `std::invalid_argument` if entries with the same ID differ.
Use `ingest()` to resolve conflicts using buffered observations and make the
message available to later windows.

To build from YAML text, pass the profile contents to `SceneBuilder::from_yaml()`.
An optional `BoxExpansion` maps ROS classification labels to a pair of distances
in metres. The first adds to the total box width and the second extends the front.

```cpp
namespace gen = t4scene::ros2::generation;
using autoware_perception_msgs::msg::ObjectClassification;

gen::BoxExpansion expansion{{ObjectClassification::CAR, {0.2, 0.5}}};
auto builder = gen::SceneBuilder::from_yaml(profile_yaml, expansion);
```

The Scene-only builders and their `_with_outputs` counterparts both write
per-frame tracked-object annotations with source `ONLINE` by default. For a
simulator ground-truth object stream, pass Scene metadata with source `SIMULATOR`. Set
`include_annotations` to false to omit them. The paired builder returns
the same Scene and a separate `PerceptionOutputs`. A window exports the observation
selected at its current frame. A range collects distinct observations selected
across its grid, each at the original measurement time. A held measurement
appears once. Missing input produces no entry, while an observed empty object
list produces a timestamped entry with no detections.


For a standalone tracked-object message in sensor coordinates, pass its
message-to-Scene rigid transform to `convert_tracked_objects()`. The 4×4
matrix is stored in row-major order. Here the axes are aligned and the sensor
origin is at (2, 0, 1) metres in the Scene frame.

```cpp
t4scene::Transform3D scene_from_message{
    1, 0, 0, 2,
    0, 1, 0, 0,
    0, 0, 1, 1,
    0, 0, 0, 1};
auto annotations = gen::convert_tracked_objects(
    tracked_objects_msg, expansion, scene_from_message);
```

See the [public header](include/t4scene_generation/generator.hpp) and the
[installed-package example](tests/generator_test.cpp) for more calls.
