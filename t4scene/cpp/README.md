# Using T4Scene in C++

Use the C++17 SDK to construct a driving Scene, read the current vehicle or
sensor observations, and exchange snapshots with a Python or C++ consumer.
A Scene groups observations on a regular time grid in nanoseconds.
`current_index` selects the decision frame.

## Install the SDK

Use CMake 3.17 or newer, a C++17 compiler, and the Protobuf development
library and compiler from your distribution. To use a prebuilt SDK, download
the C++ archive for your Ubuntu version and architecture from the
[GitHub Release](https://github.com/tier4/T4Scene/releases). Verify it against
`SHA256SUMS`, then extract the archive into your chosen install prefix. Pass
that prefix in `CMAKE_PREFIX_PATH` when configuring a consumer.

The archives provide the Scene and Protobuf targets. For native map exchange,
build from source with maps enabled and provide Lanelet2 IO, pugixml and OpenSSL.
Source builds also require Python 3 with PyYAML to generate the public label
header. On Ubuntu, install `python3-yaml` for the system interpreter. If
CMake uses a virtual environment, install `PyYAML` in that environment or
select the system interpreter with `-DPython3_EXECUTABLE=/usr/bin/python3`.
From the **repository root**, build and install to a prefix your downstream
application can access:

```bash
export T4SCENE_PREFIX="$PWD/install"
cmake -S t4scene -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$T4SCENE_PREFIX"
cmake --build build --parallel
cmake --install build
```

For native map exchange, enable the map option
at the configure step. All targets are exported by `find_package(t4scene CONFIG REQUIRED)`.

| Link target | What it provides | Additional build requirements |
| --- | --- | --- |
| `t4scene::data` | Editable records, arrays, frame selection and coordinate transforms | Included by default. The data headers use C++17 and the standard library. |
| `t4scene::protobuf` | Read and write binary snapshots with the data interface | Included by default. |
| `t4scene::protobuf_maps` | Encode, register and share native map resources | `-DT4SCENE_WITH_MAPS=ON`, Lanelet2 IO, pugixml and OpenSSL development packages. |

To require a release, pass its version, as in
`find_package(t4scene 1.0 CONFIG REQUIRED)`. A request
matches any compatible `1.x` release.

The SDK installs shared libraries, so every module in a process, such as two
Python extensions or two ROS2 components, uses one copy of the T4Scene schema.
An installed application needs `$T4SCENE_PREFIX/lib` on the loader's search
path.

To exchange a controller command, include
`<t4_scene/protobuf/control_output.hpp>` and link `t4scene::protobuf`. Set the
decision timestamp, target tire angle and target longitudinal velocity on
`t4scene::ControlOutput`. Convert it with `t4scene::protobuf::to_proto()` and
read a received message with `t4scene::protobuf::from_proto()`. The target
angle uses radians and is positive for a left turn.

To store a controller's decisions for one Scene, include
`<t4_scene/protobuf/scene.hpp>`. Create a
`t4scene::ControlOutputs batch{{scene.scene_metadata.scene_id}}` and append each
command to `batch.outputs` once. Set `batch.meta.producer` to an optional
`t4scene::OutputProducer` for provenance. Use the same `to_proto()` and
`from_proto()` functions for the batch. Each command requires a distinct
decision time, independent of the planning timestamps.

## Build a downstream application

In a new application directory, save this as `main.cpp`. The Scene has one
history row, one current row and one future row, spaced 100 ms apart.
It prints the current timestamp and x component of velocity
in Scene coordinates, then writes a snapshot that Python can also read.

```cpp
#include <cstdint>
#include <fstream>
#include <iostream>
#include <t4_scene/protobuf/scene.hpp>

int main() {
  t4scene::T4Scene scene;
  scene.scene_metadata.scene_id = "drive-01";
  scene.timestamps_ns = t4scene::Array<std::int64_t>::from_values(
      {900000000, 1000000000, 1100000000}, {3});
  scene.current_index = 1;
  scene.ego.emplace();
  scene.ego->velocities_3d = t4scene::Array<double>::from_values(
      {4., 0., 0., 5., 0., 0., 6., 0., 0.}, {3, 3});
  scene.validate();
  const auto frame = scene.current_frame();
  std::cout << frame.timestamp_ns << " ns, "
            << frame.ego_status->ego_velocity_3d->at(0) << " m/s\n";

  std::ofstream file("drive-01.pb", std::ios::binary);
  return file && t4scene::protobuf::to_proto(scene).SerializeToOstream(&file) ? 0 : 1;
}
```

Save the following `CMakeLists.txt` beside it:

```cmake
cmake_minimum_required(VERSION 3.17)
project(read_scene LANGUAGES CXX)
find_package(t4scene CONFIG REQUIRED)
add_executable(read_scene main.cpp)
target_link_libraries(read_scene PRIVATE t4scene::protobuf)
```

In the application directory, using the prefix from the installation step:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$T4SCENE_PREFIX"
cmake --build build
./build/read_scene
```

Expected output is `1000000000 ns, 5 m/s`. The file `drive-01.pb` is in the
working directory. To read it back, parse a `t4scene::protobuf::T4Scene`
with `ParseFromIstream`, check the returned boolean, then call
`t4scene::protobuf::from_proto(message)`. For a complete reader, see the
[installed C++ exchange example](../tests/scene_exchange.cpp).

On ROS2 Humble, when combining xtensor with the maps-enabled SDK, call
`find_package(xtensor CONFIG REQUIRED)` before
`find_package(t4scene CONFIG REQUIRED)` so xtensor can find the system oneTBB
configuration.

Include `<t4_scene/perception_labels_v1.hpp>` to use the public category enum,
for example `t4scene::PerceptionLabelV1::CAR`. The header is available through
the `t4scene::data` target.

Create a `t4scene::PlanningOutputs batch{{scene.scene_metadata.scene_id}}`
and append decisions to `batch.outputs`. Each decision can include
`longitudinal_velocity_mps`, `acceleration_mps2` and `front_wheel_angle_rad` as
independent optional `Array<double>` values. Their shape matches the first
two dimensions of `poses`. For observations, use
`t4scene::PerceptionOutputs` and populate `batch.meta.source_label_names`
once when the detections carry source-specific IDs. A source ID can be any `uint32_t`, including 0. Mask a row when its source ID is missing. Use
`row.as_objects(batch.meta.source_label_names)` to extract standalone objects. Each record carries its
own timestamp. Encode a batch with
`t4scene::protobuf::to_proto(batch)`.

## Choose an operation

| I want to… | Use |
| --- | --- |
| Read a frame or keep a time window | Include `<t4_scene/scene.hpp>`. Use `scene.frame_at(i)` or `scene.slice_time(start, stop)`. The half-open interval must retain the current row. |
| Work in ego or local coordinates | `scene.reanchor()` uses the current ego pose when available. Supply `scene.reanchor(t4scene::Pose2D{x, y, yaw})` for an explicit origin in metres and radians. The result retains the same timestamps and current row. |
| Align map geometry, find a lane's lights, or send maps between workers | Follow the [C++ map guide](maps.md) for the headers, encoding choice and resource lifetime. |
| Validate Scene data | Call `scene.validate()` for structural checks. Use [consumer requirements](#declare-the-scene-inputs-a-consumer-needs) for required blocks and frame counts. |
| Return or read a planner's trajectories | Append a `PlanningOutput` with a trajectory origin to `batch.outputs`. Include `<t4_scene/protobuf/scene.hpp>` for the codecs. See the [plan contract](../proto/README.md#planning-trajectories). |
| Work with xtensor | Include `<t4_scene/xtensor.hpp>` in a consumer with xtensor installed. See [borrowing, copying and adapting arrays](tests/xtensor_test.cpp). |
| Generate a Scene from ROS2 | Use the [ROS2 Scene generator](https://github.com/tier4/T4Scene/blob/main/ros2/t4scene_generation/cpp/README.md) for bags and live message buffers. |

After editing public records, call `scene.validate()` once before iterating.
`frame_at` and `slice_time` check the ranges they access. Read a known goal
from `frame.goal_pose_3d` as a 4×4 goal-to-Scene transform, and the pose its
route starts from as `frame.start_pose_3d`.
`frame.ego_status->position_covariance_3d` is the 3×3 covariance of the ego
position in Scene axes, in m². A fully masked goal, route start, covariance or
ego vector yields `std::nullopt` on the frame. A window carries only
its selected routes and omits the route table when every selection is missing.

**Ownership.** Frame and slice array handles retain their underlying storage.
Call `clone()` before editing shared array values independently. A missing
optional component and a present array with masked elements carry different
information. See the [ownership and slicing examples](tests/records_test.cpp).

**Model-owned fields.** For a nonempty `model_data`, supply a callback as the
third argument of `slice_time(start, stop, callback)` or the second argument of
`reanchor(origin, callback)`. The first callback receives the original payload
and both time bounds. The second receives the payload and the old-to-new
4×4 transform. Return the replacement `ModelData` or `std::nullopt` to discard
it. Absent and empty payloads pass through.

## Declare the Scene inputs a consumer needs

Include `<t4_scene/requirements.hpp>` and link `t4scene::data`. For the three-row
Scene above, a planner can require ego data and request a goal when available.

```cpp
const t4scene::SceneRequirements inputs{{"ego"}, {"goal"}, 1, 1};
// A source with selective loading can request inputs.requested_fields().
inputs.validate(scene);
```

The constructor takes required blocks, optional blocks, minimum history rows
and minimum future rows, in that order. Both sets default to empty and both
counts default to zero. Counts exclude the current row. Required blocks take
precedence on overlap. The [field names and meanings](../python/README.md#declare-the-scene-inputs-a-consumer-needs)
are shared across languages. Invalid declarations, missing required blocks
and insufficient rows throw `std::invalid_argument`. Check per-row observation
validity, sampling interval and model-specific values in the consumer.
See the [installed data consumer](tests/records_test.cpp).

## Run the tests

Back at the repository root, build the tests as a consumer of the installed SDK:

```bash
cmake -S t4scene/cpp/tests -B build-cpp-tests -DCMAKE_PREFIX_PATH="$T4SCENE_PREFIX"
cmake --build build-cpp-tests --parallel
(cd build-cpp-tests && ctest --output-on-failure)
```

Map cases run when the map target is installed. For xtensor
coverage, install xtensor and configure the tests with `-DT4SCENE_TEST_XTENSOR=ON`.
See also the [Python/C++ exchange tests](../tests/README.md).
