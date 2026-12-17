# Using T4Scene in Python

Use `T4Scene` to build a driving Scene from arrays, read observations at a
decision time, or exchange the result with another Python or C++ application.
A Scene stores a regular grid of reference times in nanoseconds. Its
`current_index` selects the decision frame. Each component, such as ego motion
or traffic lights, can also carry the time of its own measurement.

## Install the SDK

From the **repository root**, with Python 3.10 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The base package includes NumPy, the generated Protobuf bindings, and Shapely
for polygon validation. For ROS2 messages or bag input, see the
[ROS2 Scene generator](https://github.com/tier4/T4Scene/blob/main/ros2/t4scene_generation/README.md).
Install extras for the operations your application uses. For example,
`python -m pip install ".[maps]"` adds native map support.

| Extra | When to install it |
| --- | --- |
| `maps` | Load and exchange native Lanelet2 geometry or query which lights control a lane. |
| `tensor` | Work with Torch tensors on your chosen device. |

## Build a Scene and read the current frame

This window has three ego velocity observations, 100 ms apart. The middle row
is the decision frame. Run the Python examples in this section in order.

```python
import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

scene = T4Scene(
    SceneMetadata("drive-01"),
    timestamps_ns=np.array([900_000_000, 1_000_000_000, 1_100_000_000], dtype=np.int64),
    current_index=1,
    ego=EgoSequence(velocities_3d=np.array([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]])),
)
scene.validate()
frame = scene.current_frame
print(frame.timestamp_ns, frame.ego_status.ego_velocity_3d.tolist())
# 1000000000 [5.0, 0.0, 0.0]
```

After editing public fields, call `scene.validate()` before selecting frames
or slices. An entirely masked ego vector becomes `None` on a frame.
A partly known vector retains its component mask. A window keeps only routes
selected by its rows and omits routes if all are missing.
NumPy time-column slices share storage and reject writes through the view.
Treat shared sensor payloads and Torch views as read-only.

`frame_at(i)` reads row `i`. To keep only history and current, use
`scene.slice_time(0, int(scene.current_index) + 1)`. The interval includes its
start, excludes its stop, and must contain the current row. Observations keep
their measurement times. An absent component is `None`. NumPy masks identify
unavailable values within a present array.

When reading ego columns in bulk, apply `scene.ego.available` if present,
including when reducing derived values such as `longitudinal_speeds`. Raw
storage can hold values for an unavailable row. For row-wise access,
`scene.frame_at(i).ego_status` returns `None` for that row.

When using `EgoStatus.from_planar()` or `EgoSequence.from_planar()`, supply
`(x, y, yaw)` for each pose and both x and y components for each velocity
or acceleration. Mask an unknown component.

## Exchange a controller command

`ControlOutput` carries the targets a controller computes for a decision time.
Supply target tire steering angle in radians and target longitudinal velocity in
m/s. Positive steering turns left. You can also supply acceleration, tire
steering rate and longitudinal jerk.

```python
from t4scene import ControlOutput

command = ControlOutput(
    timestamp_ns=scene.current_frame.timestamp_ns,
    steering_tire_angle_rad=0.05,
    velocity_mps=4.0,
)
payload = command.to_proto().SerializeToString()
```

Read a received message with `ControlOutput.from_proto()`.

## Store controller decisions for one Scene

Collect commands at the controller's own frequency. Each decision must have a
unique timestamp in the batch. Keep the Scene ID even for an empty batch.
The producer name and revision are optional.

```python
from pathlib import Path
from t4scene import ControlOutputMetadata, ControlOutputs, OutputProducer
from t4scene.protobuf import control_outputs_pb2

meta = ControlOutputMetadata(scene.scene_metadata.scene_id, OutputProducer("follower", "r1"))
commands = ControlOutputs(meta, [command])
path = Path("control_outputs.pb")
path.write_bytes(commands.to_proto().SerializeToString())
stored = ControlOutputs.from_proto(control_outputs_pb2.ControlOutputs.FromString(path.read_bytes()))
```

See the [Python and C++ exchange tests](../tests/test_cpp_exchange.py) for
multiple control ticks and optional targets.

## Read goals and Scene registration

Read the current goal from `scene.goal_pose_3d` or another row's goal from
`scene.frame_at(i).goal_pose_3d`. A known goal is a 4×4 goal-to-Scene
transform. A missing goal returns `None`. For planar coordinates,
`planar_pose()` from `t4scene.data.ego` projects the transform to
`(x, y, yaw)`. See the
[goal exchange example](tests/test_goal_poses_3d.py).

The pose a route starts from is read the same way, from
`scene.start_pose_3d` or `scene.frame_at(i).start_pose_3d`. It tells a
stop where the mission began from a stop along the route, which the route's lanes
cannot: a mission can begin outside the first lane. See the
[route start example](tests/test_start_poses_3d.py).

## Read how well the ego position is known

`scene.ego.position_covariances_3d` holds a 3×3 covariance of the ego position
for each row, in Scene axes and m². Its diagonal holds the variances along x, y
and z. A row whose source reported no estimate is masked, and
`ego.at(i).position_covariance_3d` is then `None`. `reanchor()` rotates the
covariance with the Scene. For Torch float32 covariances, the SDK rotates in
double precision and keeps the tensor dtype, device and gradient. If rounding
back would fail validation, it lifts the diagonal by the rounding error. See
the [position covariance example](tests/test_position_covariance.py).

Set `scene.global_origin_3d` to a 4×4 Scene-to-world transform.
`scene.global_origin` projects it to the read-only planar pose `(x, y, yaw)`,
with metres and radians. Map origins and ego poses use the same component
order. A heading decoded from a rotation lies between −π and π. An
unregistered Scene returns `None` for both.

## Declare the Scene inputs a consumer needs

A planner or evaluator can declare its required and optional blocks before a
source loads a window. For example, this consumer can use a goal when available
and needs one reference row before and one after the decision frame.

```python
from t4scene.requirements import SceneRequirements

inputs = SceneRequirements(
    fields={"ego"},
    optional_fields={"goal"},
    history_frames=1,
    future_frames=1,
)
# A source with selective loading can request inputs.requested_fields.
inputs.validate(scene)
```

Both sets accept `ego`, `annotations`, `map`, `route`, `traffic_lights`, `cameras`,
`lidar`, `goal`, `start` and `model_data`. Required fields take precedence on
overlap. `route` checks `scene.routes`. `goal` checks `scene.goal_poses_3d` and
`start` checks `scene.start_poses_3d`.
`t4scene.requirements.FIELD_MEMBERS` is that table: each field name and the `T4Scene` member that holds it.
The frame minima default to zero and exclude the current row.
Missing required blocks or insufficient rows raise `ValueError`.
A present block can contain masked values or empty observations. Consumers
check their own per-row validity, sampling interval and model-specific keys.
See the [coverage examples](tests/test_requirements.py).

## Save a Scene and read it back

Continue with the Scene above. This writes one binary snapshot in the current
directory. A C++ reader can open the same file.

```python
from pathlib import Path
from t4scene.protobuf import t4_scene_pb2

path = Path("drive-01.pb")
path.write_bytes(scene.to_proto().SerializeToString())
restored = T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(path.read_bytes()))
print(restored.scene_metadata.scene_id)  # drive-01
```

To read two rows from the stored Scene, pass their half-open bounds to `from_proto`:

```python
message = t4_scene_pb2.T4Scene.FromString(path.read_bytes())
window = T4Scene.from_proto(message, rows=(0, 2))
assert window.current_index == 1
```

The result equals `restored.slice_time(0, 2)`. Camera, LiDAR and track-ID rows
are decoded only for the selected window. Some numeric columns are read in full
before slicing. `current_index` is an index into the stored rows and defaults
to the stored one. A Scene with nonempty `model_data` needs a
`slice_model_data(payload, start, stop)` callback, as `slice_time` does; it gets
the window's bounds in the stored rows.
See the [window examples](tests/test_scene_window_decode.py).

Serialization takes a CPU snapshot of tensor data. If your Scene has loaded
map geometry, export the map once and use the resource store when encoding
each Scene. See [working with maps](maps.md#exchange-a-map-once).

## Return a plan for a Scene

Collect planning decisions in a batch for the input Scene. Each plan sets the
time origin for its trajectories.

```python
import numpy as np
from t4scene import PlanningOutputMetadata, PlanningOutput, PlanningOutputs
from t4scene.protobuf import planning_output_pb2

poses = np.zeros((2, 3, 3))
poses[..., 0] = [2.5, 5.0, 7.5]
plan = PlanningOutput(
    timestamp_ns=int(scene.timestamps_ns[scene.current_index]),
    interval_ns=500_000_000,
    poses=poses,
    scores=np.array([0.8, 0.2]),
    longitudinal_velocity_mps=np.full((2, 3), 5.0),
)
print(plan.timestamps_ns())
meta = PlanningOutputMetadata(scene_id=scene.scene_metadata.scene_id)
payload = PlanningOutputs(meta, outputs=[plan]).to_proto().SerializeToString()
batch = PlanningOutputs.from_proto(planning_output_pb2.PlanningOutputs.FromString(payload))
assert batch.meta.scene_id == scene.scene_metadata.scene_id
assert batch.outputs[0].timestamp_ns == plan.timestamp_ns
```

Use `PlanningOutput.validate_batch(plans)` before advancing independent simulation
sessions. Predictions from different Scenes can share a timestamp and use
different candidate grids. To store decisions for one Scene, use
`PlanningOutputs.validate()`, which also checks the metadata and rejects
duplicate timestamps. Both calls check every candidate and motion target.
For Torch inputs, validation checks shapes and dtypes directly and combines
finiteness checks on each device. A valid batch reads one result per device
without copying trajectories to the host. An invalid batch can require
additional reads to identify the field.

The optional `longitudinal_velocity_mps`, `acceleration_mps2` and
`front_wheel_angle_rad` arrays each have shape `poses.shape[:2]`. Leave a field
as `None` when the model does not supply it. Encoding takes a detached snapshot
and leaves the original tensors and gradients intact.
See the [trajectory contract](../proto/README.md#planning-trajectories).

Import `PerceptionLabelV1` from `t4scene.taxonomy` for public object categories
such as `PerceptionLabelV1.CAR`.

Use `PerceptionOutputs` for detections. Each record carries its measurement time.
Source IDs range from 0 to 4,294,967,295. Store zero-based class IDs directly
and mask rows whose source ID is missing. Packed NumPy columns and the wire format
use uint32. Torch uses int64 for indexing and computation across that full range. Set
`PerceptionOutputMetadata.source_label_names` to an ID-to-name mapping such as
`{7: "car", 42: "pedestrian.child"}` once per batch. To extract a standalone object batch with those names, call
`row.as_objects(source_label_names=batch.meta.source_label_names)`.
Tensor encoding takes a detached CPU snapshot. See the [wire contract](../proto/README.md#object-labels-and-perception-output).

## Label a Scene

Supply whole-Scene tags when constructing the Scene metadata, for example
`SceneMetadata("drive/0001", tags=("maneuver:lane_change", "traffic:merging"))`.

## Choose an operation

| I want to… | Use |
| --- | --- |
| Express a Scene in local axes | `scene.reanchor((x, y, yaw))`, with metres and radians in the original Scene. Omit the origin to use the current ego pose when available. The time grid and current index stay the same. |
| Load an Autoware map | `t4scene.autoware.load_autoware_map(osm, projector_info)`. See [Autoware maps](maps.md#load-an-autoware-lanelet2-map). |
| Align a map or look up a signal | `map_to_scene(scene)` and `traffic_light_group_ids(map_data, lane_id)`. See [coordinates, routes and lights](maps.md). |
| Validate Scene data | `scene.validate()` checks the data structure. An adapter can then check the fields and time coverage its model needs. |
| Use tensors for model inputs | `to_torch` and `to_numpy` in `t4scene.data.array_ops` convert numeric fields explicitly. See [Torch examples](tests/test_torch_scene.py). |
| Create windows from a bag or live messages | Use the [ROS2 Scene generator](https://github.com/tier4/T4Scene/blob/main/ros2/t4scene_generation/python/README.md) for message selection and resampling. |

Reanchoring subtracts the origin from point coordinates before rotating them.
Supply projected world coordinates in float64 to preserve sub-metre offsets.
Reanchoring and map alignment perform world registration arithmetic in at least
float64, even when both inputs are float32. NumPy fields keep the promoted
precision when reanchored with either a NumPy or a Torch origin.
Local Torch geometry keeps its floating dtype with a float32 minimum, including
inside autocast. Use float64 tensors if local point coordinates still have
projected-map magnitudes. The [map guide](maps.md) describes the result dtype
for relative map transforms.

**Model-owned fields.** If `scene.model_data` is nonempty, pass a callback when
slicing or changing axes. `slice_model_data(payload, start, stop)` receives the
time bounds. `reanchor_model_data(payload, old_to_new)` receives the 4×4
old-Scene-to-new-Scene transform, computed in at least double precision.
Use the transform's dtype when applying it to Torch payloads. Treat the input
as read-only and return the replacement dictionary, or return `None` to
rebuild features later. For example,
`scene.reanchor((10., 20., 0.), reanchor_model_data=lambda payload, matrix: None)`
discards cached features in the new Scene. Absent and empty dictionaries skip
the callback. Dense Torch geometry retains its gradient graph. When combining
masked NumPy observations with a Torch origin, supply a fixed origin.

## Install in another project

Install the standalone SDK from the [GitHub Release](https://github.com/tier4/T4Scene/releases/tag/v1.1.0).
Control outputs and optional trajectory targets require version 1.1.0 or later.

```bash
python -m pip install 't4scene @ https://github.com/tier4/T4Scene/releases/download/v1.1.0/t4scene-1.1.0-py3-none-any.whl'
```

If your Python package index carries the release, you can install it by name.

```bash
python -m pip install 't4scene==1.1.0'
```

Add `[maps]` for native Lanelet2 maps or `[tensor]` for PyTorch tensors.

For a source install, pin the release tag. The installer needs read access to
the repository.

```bash
python -m pip install 't4scene @ git+https://github.com/tier4/T4Scene.git@v1.1.0'
```

Use the same `t4scene @ git+https://...` requirement in your project's
dependencies. To pin the exact release commit, replace the tag with its
commit SHA.

When downloading the wheel manually, check it against the published
`SHA256SUMS` file before installing it.

To build a wheel yourself, check out the release tag and run these commands
from the repository root:

```bash
python -m pip install build
python -m build --wheel
```

Install the wheel from `dist/` in the consuming environment with
`python -m pip install /path/to/the-wheel.whl`. For ROS2 input, install the
[ROS2 generator](../../ros2/t4scene_generation/README.md) separately.

## Run the tests

From the repository root, test the installed SDK:

```bash
python -m pip install ".[dev,maps]"
python -I -m pytest t4scene/python/tests -q
```

Add the `tensor` extra to exercise Torch cases. For Python/C++ round trips,
see the [exchange tests](../tests/README.md).
