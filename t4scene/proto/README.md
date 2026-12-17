# T4Scene wire contract

The schema defines how Python and C++ exchange Scenes, including units,
coordinates, timestamps, and missing values. All messages share the package
`t4scene.protobuf`. The Scene is defined in [t4_scene.proto](t4_scene/protobuf/t4_scene.proto).
[common.proto](t4_scene/protobuf/common.proto) holds arrays, coordinates and producer information.
[objects.proto](t4_scene/protobuf/objects.proto) defines grouped object geometry and the reference
object sequence carried by a Scene.
[perception_output.proto](t4_scene/protobuf/perception_output.proto) defines perception observations
and [planning_output.proto](t4_scene/protobuf/planning_output.proto) defines planning decisions.
[control_output.proto](t4_scene/protobuf/control_output.proto) defines one control decision.
[control_outputs.proto](t4_scene/protobuf/control_outputs.proto) groups decisions for storage.

The fully qualified Scene message name is `t4scene.protobuf.T4Scene`.

## Build and codec entry points

When generating your own bindings, use `t4scene/proto` as the Protobuf include
root and compile the `t4_scene/protobuf/*.proto` files. The SDK installs
the same schema tree under `share/t4scene` in the C++ install prefix.

Python installation from the repository root generates bindings and type stubs:

```bash
python -m pip install .
```

Import the generated message modules with `from t4scene.protobuf import t4_scene_pb2`
for the Scene. Use `perception_output_pb2`, `planning_output_pb2`, `control_output_pb2`
and `control_outputs_pb2` for module outputs and `common_pb2` for shared fields such as `NumericArray`.

Use serialized bytes when passing a snapshot between worker processes.

```python
import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.protobuf import from_proto, to_proto, t4_scene_pb2

scene = T4Scene(
    SceneMetadata("example"),
    timestamps_ns=np.array([1_000_000_000, 1_100_000_000], dtype=np.int64),
    current_index=1,
)
payload = to_proto(scene).SerializeToString()
restored = from_proto(t4_scene_pb2.T4Scene.FromString(payload))
```

`scene.to_proto()` and `T4Scene.from_proto(...)` are equivalent convenience
methods. Checked conversion validates the Scene by default. `validate=False`
skips semantic Scene checks; numeric shape/dtype, supported
field and route-index checks remain active.

For C++ exchange, [install the SDK](../cpp/README.md#install-the-sdk),
use `find_package(t4scene CONFIG REQUIRED)`, and link `t4scene::protobuf`.
Headers are installed under `t4_scene/protobuf/`. The codec converts between
the SDK record `t4scene::T4Scene` and the generated message
`t4scene::protobuf::T4Scene`.

## Control targets

`ControlOutput` carries one trajectory follower decision. `timestamp_ns` uses
the input Scene's clock. The required targets are the front road-wheel angle
in radians (positive left) and the signed longitudinal velocity in m/s
(positive forward). Acceleration and jerk are optional signed longitudinal
targets in m/s² and m/s³. The optional steering rotation rate is the desired
rate of change of the tire angle in rad/s. Presence distinguishes a zero target
from an unspecified target. The receiving vehicle adapter defines how it
executes these targets.

A runner may send a `PlanningOutput` and a `ControlOutput` together. The plan
timestamp identifies the reference pose for its future waypoints. The command
timestamp identifies when the controller produced its targets on the Scene
clock. Keep both timestamps when a controller tracks an earlier plan.

One control decision combines lateral and longitudinal targets at the same
decision time. This format does not preserve separate axis timestamps or
scheduled execution times such as Autoware's `control_time`.

For storage, write a separate `ControlOutputs` batch alongside the Scene.
Its required `ControlOutputMetadata` identifies the Scene and optionally the
controller. Record a command once when the controller issues it. A simulator
may apply that command for multiple steps before the next decision.

Encode and decode with Python `ControlOutput.to_proto()` and
`ControlOutput.from_proto(message)`. In C++, include
`<t4_scene/protobuf/control_output.hpp>` and use `to_proto` and `from_proto`.
For batches, use Python `ControlOutputs` or the corresponding C++ overloads
in `<t4_scene/protobuf/scene.hpp>`.

## Scene representation

| Data | Wire representation |
|---|---|
| Identity/time | Scene and recording IDs, tags, uniform int64-nanosecond grid, current index and optional source indices. |
| Ego | Canonical 3D pose/motion columns and shared vehicle dimensions. |
| Object annotations | Packed box/cylinder/polygon columns, temporal offsets/availability and nullable IDs. |
| Coordinates/goals | One optional Scene-to-world transform and per-time 4×4 goal-to-Scene transforms. |
| Cameras | Per-time named cameras with loaded RGB pixels, calibration and reference times. |
| LiDAR | Loaded point arrays with column meanings and reference times. |
| Map/routes/signals | Map-resource reference metadata, indexed route observations and packed raw signals. |
| Model data | Optional opaque dictionary of strings and numeric arrays. |

`SceneMetadata.scene_id` is the nonempty, unique ID of an immutable input Scene.
The producer assigns it when publishing the Scene. Consumers carry the same
opaque string through reads, partial loads, re-encodings and module outputs.
Publishing a changed input requires a new ID.

`SceneMetadata.vehicle_id` is the data source's identifier for the vehicle
that recorded the Scene. Omit it when unknown. A supplied identifier must be a
nonempty string.

A v0.1.0 Scene could have an empty ID. To migrate one, parse the wire message
first and assign an ID that uniquely identifies this stored Scene. Persist the
updated message so subsequent reads and outputs use the same ID:

```python
wire = t4_scene_pb2.T4Scene.FromString(payload)
if not wire.scene_metadata.scene_id:
    wire.scene_metadata.scene_id = stable_scene_id  # Assigned by the producer for this Scene.
scene = T4Scene.from_proto(wire)
payload = wire.SerializeToString()
```

`model_data` preserves absence versus an empty dictionary. Key meanings and
array semantics belong to the consumer. Unsupported Python or wire values are
rejected, including with `validate=False`.

The wire format preserves columns and packed boundaries. An availability flag
distinguishes a missing annotation batch from an observed empty set. Camera and
LiDAR row wrappers distinguish missing entries from present empty payloads.
Frame access is derived from these columns.

The optional Scene-to-world transform `global_origin_3d` stores a 3×3
rotation and a 3D translation. Each row of `goal_poses_3d` stores a
4×4 goal-to-Scene transform or is fully masked if the goal is unavailable.
`start_poses_3d` stores, in the same form, the pose the route of each row
starts from.
A flat source can encode either transform with translation `(x, y, 0)`
and a rotation about the z axis. A planar map origin uses the `Pose2D`
fields `x`, `y`, `cos_yaw` and `sin_yaw` on the wire. Both SDKs expose
`(x, y, yaw)` and recover the angle with `atan2(sin_yaw, cos_yaw)`.

## Box and cylinder dimensions

Both groups use a float64 `dimensions[N,3]` column for width, length and
height in object axes, in metres. Cylinders preserve both reported horizontal
extents, which can differ.

## Object labels and perception output

`ObjectSequence` stores a time sequence of object batches. The field
`T4Scene.annotations` uses it for reference annotations. Its `values` store
grouped geometry and integer labels. It stores the group offsets, frame availability
and observation times. `SceneMetadata.object_annotation_source` describes the
origin of the reference objects when known. Use `SIMULATOR` for ground truth
exported from simulator world state, `ONLINE` for runtime perception used as
reference objects (including during simulation), `HUMAN` for manual labels,
and `AUTO_LABEL` for offline auto-labeling. A missing object sequence
means the Scene has no object annotations. In a present sequence,
`available[i] = false` means frame i has no object annotation. A known frame
can contain zero objects.

As in v0.1.0, the protobuf field and ProtoJSON key are both `annotations`,
and the field number is 6. Use `scene.annotations` for the full sequence and
`scene.frame_at(i).annotations` for the objects at one frame.

A present `PerceptionOutput` represents an observation, including an observed
empty batch. A missing observation produces no record. Its required
`timestamp_ns` is the original measurement time. Each geometry group carries
its object rows and optional float64 label and existence probabilities, aligned
one-to-one with those rows. Known probabilities are finite and in [0,1].
A mask denotes an unknown probability.

All object labels use the [public catalog](../taxonomy/perception-labels-v1.yaml).
Its IDs and meanings are append-only. Producers map source classes to these IDs.
A missing public class has a masked label. An explicit `unknown` class has the
unmasked label 0.
For example, an adult pedestrian can carry the public label `pedestrian` and
a source label for `pedestrian.adult`. Each geometry group's optional
`source_label` is a uint32 array with one ID per object and a mask for
unknown values. The IDs come from the producer and may be sparse. Producers whose classes start
at 0 can store those IDs directly. An unmasked 0 identifies the class mapped to 0.
For example, `{7: "car", 42: "pedestrian.child"}` gives ID 42 the same meaning
regardless of entry order. On the wire, `source_label_names` maps uint32 keys to nonempty names.

Reference objects use `ObjectSequence.source_label_names` across all times and
geometry groups. Packing frames merges their maps and preserves their IDs.
If two frames give one ID different names, packing fails. Standalone `Objects`
carry their own map. Perception observations share
`PerceptionOutputs.meta.source_label_names` for the whole batch.

## Canonical ego motion

The ego vehicle frame is `base_link`. Its origin lies on the ground plane, longitudinally at
the vehicle's reference point (for an Autoware vehicle, below the centre of the rear axle),
with x forward, y left and z up. Ego poses map this frame into Scene axes, so a pose's height
is that of the ground under the vehicle, not of an axle or of the body. `EgoShape` offsets are
distances along x from `base_link`: `base_link_to_front` to the front bumper and
`base_link_to_rear_axle` to the rear axle (positive when `base_link` is ahead of it; zero for an
Autoware vehicle). The body box is centred `base_link_to_front - length / 2` ahead of
`base_link`.

`poses_3d`, `velocities_3d`, `accelerations_3d` and `angular_velocities_3d`
are the stored pose/motion columns. Spatial vectors use Scene axes. Python
planar, longitudinal and vehicle-axis properties are derived, not serialized
copies. Translation can be partially masked; rotation is fully known or fully
masked. `from_planar` explicitly assumes zero roll/pitch while retaining unknown
height and vertical motion.

`position_covariances_3d` stores the covariance of the ego position for each
row as a symmetric positive semidefinite 3×3 matrix in Scene axes, in m². A row
is fully known or fully masked. Under a change of Scene axes by a rotation `R`
it becomes `R C Rᵀ`. It covers the position only: the orientation part of a
source's pose covariance is not stored.

Both SDKs and the ROS2 generator apply one rule to a known row, with
`τ = 1e-9 · (1 + |trace C|)`. The entries are finite. `C` is symmetric: the
differences of its three pairs of mirrored entries have a Euclidean norm of at
most `τ`. `C` is positive semidefinite: its symmetric part plus `τ I` has a
Cholesky factor, so every eigenvalue is above `-τ`. The tolerance is
independent of the Scene axes. Both SDKs use the symmetric part of
`R C Rᵀ` when reanchoring.

Vehicle-axis angular properties and vehicle-z yaw rate are projections of
canonical storage. Tilted poses can require more than one known motion axis;
projection masks follow those dependencies. Acceleration projection requires
matching known acceleration and odometry timestamps. See the
[ego definitions](../python/t4scene/data/ego.py) for exact properties.

## Numeric data, presence and time

Scene reference timestamps use signed int64 nanoseconds on one clock. They are
fully known, strictly increasing and uniformly spaced:

```text
timestamps_ns[i] = anchor_ns + (i - current_index) * interval_ns
```

The interval is positive and is not restricted to 100 ms. A one-row Scene has
an anchor but no inferable interval. The codec neither acquires observations
nor changes their temporal alignment.

A component time identifies the time represented by its value. It can differ
from the Scene reference time. Selection or a coordinate transform alone does
not change it. Masked component times mean unknown; zero is valid.

A producer leaves a component time unknown when the source cannot vouch for it,
rather than writing a value it knows to be wrong. For example, a camera's
`timestamp_ns` is absent when the recording gives several different images of
that camera the same time: the image is still that row's image, but its time is
not known. A consumer that needs an image's time (to project points or objects
into it, to compensate motion, or to join other data by time) skips that use for
the image. It does not substitute the Scene reference time.

Numeric arrays carry dtype, shape and C-order little-endian bytes. Field
comments specify required dtypes/shapes. Codecs reject lossy casts, malformed
byte lengths, invalid Boolean bytes and masked structural values. Fixed-size
vectors and transforms use dedicated messages.

- An absent field means unavailable data.
- A present empty route/sensor collection is a valid empty observation.
- Offsets and availability describe packed per-time rows.
- Masks describe unknown elements; known zero/false remains valid.
- Structural times, IDs, offsets and availability cannot be masked.
- Masked numeric payload entries are encoded as zero with their original dtype.

Loaded pixels and points travel inline. The fifth LiDAR column retains its
producer-defined meaning. Python Scene records retain the fields known to the
installed SDK. Forward the original bytes to relay the complete payload.

## Map references

A wire `MapReference` carries the resource SHA-256, optional source `map_id`,
scope, elevation availability and optional planar/3D map-to-world origins.
The digest covers the encoding prefix, projection and exact resource bytes.
A separate `MapResource` holds the static geometry. Send it once and reuse
its reference across Scenes. The Python and C++ map stores verify resources
before exposing the native map. Use `LANELET2_OSM` with `LOCAL_METERS` for
cross-language exchange. Python also supports `SIMPLE_LANELET2_SNAPSHOT`.
C++ also supports `LANELET2_BIN`, the native `.bin` archive produced by
`lanelet2_io`, for compatible Lanelet2 and Boost runtimes. Both endpoints
must support the map's regulatory element types. Binary resources use the
`lanelet2-bin\0local-meters\0` digest prefix. The native archive includes the
Lanelet2 ID counter, so separate exports can have different resource hashes.

In `LOCAL_METERS` OSM resources, each node gives its coordinates in metres
through `local_x`, `local_y` and `ele` tags. The latitude and longitude
attributes are auxiliary values for Lanelet2 parsing. A lanelet relation
with a custom `centerline` member requires a `devkit:centerline_inverted`
tag. Use `yes` to reverse the referenced way's point order or `no` to keep it.

In either language, `adopt` binds previously exported resource bytes to an
already loaded map. It verifies the encoding, projection and digest. The caller
must establish that the bytes came from this immutable geometry, for example by
recording the source snapshot hash alongside the exported resource.

In Python, `MapData.lanelet_map` holds loaded geometry, `MapReference` holds
an unresolved reference and `None` represents an absent map. In C++, frames
and time slices retain the `MapData::lanelet_map` shared pointer. Treat shared
geometry as immutable after publication. Source acquisition and planner-specific
lane or signal selection remain with the caller. See the
[Python map examples](../python/maps.md) and [C++ map examples](../cpp/maps.md).

## Routes over time

A `RouteData` observation contains ordered segments. Each segment has nonempty
lane alternatives and an optional preferred lane belonging to those alternatives.
An entire route may contain no segments, representing an observed empty route.
Geometry and regulatory associations stay in the shared map.

`RouteSequence.rows` contains shared observations. Its fully known int64
`indices[T]` selects one observation per Scene row: `-1` means unavailable;
a valid index can reference an empty route. Repeated observations are stored
once. Their optional original timestamps are preserved independently of grid
rows.

`scene.routes[i]`, `scene.frame_at(i).route` and `scene.route` select these
observations. Time slicing retains referenced observations and remaps indices
without changing their original times. Route-index checks apply even when
`validate=False`. Full Scene validation also checks each segment's lane
alternatives and preferred lane.

C++ `route_at(scene, row_index)` in
[`routes.hpp`](../cpp/include/t4_scene/protobuf/routes.hpp) returns a borrowed
pointer, or null for an unavailable observation. Public frame views retain
ownership while providing equivalent lookup.

## Stored module outputs

`PlanningOutputs`, `ControlOutputs` and `PerceptionOutputs` each describe one module's results
for one Scene. Join each batch to the Scene by its required `meta.scene_id`.
Each batch contains `outputs` with distinct module timestamps on the recording
clock. Records can fall between Scene grid timestamps. A perception record uses
measurement time, a planning record uses trajectory origin and a control
record uses decision time. Their counts and timestamps can differ.

`meta.producer` can identify the producing module by name and optional revision.

### Planning trajectories

`poses` is float64 `[K,N,3]`: `K` candidates of `N` poses, each `x`, `y` in
metres and `yaw` in radians. The axes are the vehicle axes at the
trajectory origin, with x forward and y left. The origin is
the required `PlanningOutput.timestamp_ns`. Reanchoring the Scene preserves those axes. Pose `n` (from zero) of
every candidate is at `origin + (n + 1) * interval_ns`. The first pose is one
interval after the origin. `interval_ns` is positive and need not
equal the Scene's step. Candidate 0 is the plan the planner selects. Optional
`scores` float64 `[K]` rank the candidates, higher preferred, on a scale the
producer defines.

A plan may also provide any of these float64 arrays of shape `[K,N]`. Entry
`[k,n]` refers to the same candidate and timestamp as `poses[k,n]`.

| Field | Meaning |
|---|---|
| `longitudinal_velocity_mps` | Signed longitudinal velocity in m/s, positive forward and negative in reverse |
| `acceleration_mps2` | Signed longitudinal acceleration in m/s², positive forward |
| `front_wheel_angle_rad` | Planned front tire angle in radians, positive to the left |

The planned angle is a trajectory target. The observed ego steering angle and
the controller command have separate timestamps and sources. Each array is
independently optional. An omitted array provides no values, while an array
of zeros explicitly supplies zeros. Consumers decide whether to estimate
missing quantities. Plans containing only poses remain valid.

All plan arrays must be finite and unmasked. To express a shorter plan, send
fewer poses and trim any motion arrays to the same length.

A plan can also carry the planner's `turn_indicator` decision, with the values
of `EgoSequence.turn_indicators`. An absent decision means the planner made
none, which differs from `disabled`.

Model-private values stay with the model that produced them.

Both SDKs validate these rules when encoding and decoding. See the
[Python guide](../python/README.md#return-a-plan-for-a-scene) and
[C++ guide](../cpp/README.md#choose-an-operation). What a plan is scored against,
and by which metrics, belongs to the evaluating tool.

## Scene tags

`SceneMetadata.tags` stores whole-Scene `key:value` strings in released
field 3. Dataset tools own event taxonomies and time-scoped annotations.
