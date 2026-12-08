# T4Scene wire contract

The schema defines how Python and C++ exchange Scenes, including units,
coordinates, timestamps, and missing values. It is in three files of one
package, `t4scene.protobuf`: [`common.proto`](common.proto) holds the shared data
and geometry messages (`NumericArray`, `OptionalString`, `StringColumn`,
`Vector3`, `Matrix3x3`, `Pose2D`, `RigidTransform3D`),
[`t4_scene.proto`](t4_scene.proto) the Scene and its tag sets, and
[`ego_plan.proto`](ego_plan.proto) `EgoPlan`, `EgoPlans` and `PlanSource`. The
schema identity is recorded in [LICENSE](../../LICENSE).

The fully qualified Scene message name is `t4scene.protobuf.T4Scene`.

## Build and codec entry points

Python installation from the repository root generates bindings and type stubs:

```bash
python -m pip install .
```

Import the generated message modules with `from t4scene.protobuf import t4_scene_pb2`
for the Scene, `ego_plan_pb2` for plans and `common_pb2` for the shared messages,
for example `common_pb2.NumericArray`.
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

## Scene representation

| Data | Wire representation |
|---|---|
| Identity/time | Scene and recording IDs, tags, uniform int64-nanosecond grid, current index and optional source indices. |
| Ego | Canonical 3D pose/motion columns and shared vehicle dimensions. |
| Annotations | Packed box/cylinder/polygon columns, temporal offsets/availability and nullable IDs. |
| Coordinates/goals | One optional Scene-to-world transform and per-time 4×4 goal-to-Scene transforms. |
| Cameras | Per-time named cameras with loaded RGB pixels, calibration and reference times. |
| LiDAR | Loaded point arrays with column meanings and reference times. |
| Map/routes/signals | Map-resource reference metadata, indexed route observations and packed raw signals. |
| Model data | Optional opaque dictionary of strings and numeric arrays. |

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

## Object confidence

Annotations are often a tracker's or an auto-labeler's output rather than human
labels. Every group can carry how sure its producer is of each object, as two
optional float64 `[N]` columns in [0, 1]:

- `label_probabilities`: the probability that `labels[i]` is the object's class
  (a tracker's classification probability, an auto-labeler's score);
- `existence_probabilities`: the probability that the object exists.

A masked value is unknown. An absent column means the producer stated none, as
for human labels. Both columns follow selection and slicing with their objects.

## Annotation source and classes

`AnnotationSequence.source` states who made a Scene's annotations:

- `HUMAN`: people annotated them;
- `ONLINE`: the vehicle's own perception output, recorded while driving;
- `AUTO_LABEL`: an offline auto-labeling model's output.

The kinds differ in what they may use. Online output is causal, made without
later observations, while an auto-labeler sees the whole recording.
`SOURCE_UNSPECIFIED` means the source is not stated.

`labels` holds a public `ObjectCategory`. A source's own class is often finer,
for example `construction_vehicle`, so each group can also carry `class_names`:
the source's class name for each object, verbatim. A missing row is unknown.

`SceneMetadata.vehicle_id` optionally names the vehicle that recorded the Scene,
as its source names it. It is the vehicle key that tag sets use.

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

## Ego plans

An `EgoPlan` is what a planner returns for one decision: one or more candidate
trajectories of the ego vehicle. It is a message of its own, never part of a
Scene. A planner, a simulator and a scorer can therefore exchange plans without
agreeing on anything but this contract.

A plan names the Scene it was made from with `scene_id` and `timestamp_ns`.
`timestamp_ns` is that Scene's decision anchor, `timestamps_ns[current_index]`.
`timestamp_ns` is required and has explicit presence: a message without it is
refused, because zero is a valid anchor. The key holds no file path and no row
index, so it stays valid when the Scene is stored elsewhere or sliced to another
window around the same anchor.

`scene_id` identifies a sample within its source, not across sources, so the key
is unique only within one source. Two recordings can both have a sample with the
same `scene_id` and anchor. An `EgoPlans` message therefore holds the plans of
one source; a reader that holds Scenes of several sources keeps one `EgoPlans`
per source, or scopes its lookups itself, for example by `scene_sha256`.

`poses` is float64 `[K,N,3]`: `K` candidates of `N` poses, each `x`, `y` in
metres and `yaw` in radians. The axes are the vehicle axes of the ego pose at
`timestamp_ns`, with x forward and y left. Reanchoring the Scene does not change
them. Pose `n` (from zero) of every candidate is at
`timestamp_ns + (n + 1) * interval_ns`: the anchor pose is not stored, and the
first pose is one interval after it. `interval_ns` is positive and need not
equal the Scene's step. Candidate 0 is the plan the planner selects. Optional
`scores` float64 `[K]` rank the candidates, higher preferred, on a scale the
producer defines.

Every pose and score is finite and known: a plan has no masked elements. To
express a shorter plan, send fewer poses.

A plan can also carry the planner's `turn_indicator` decision, with the values
of `EgoSequence.turn_indicators`. An absent decision means the planner made
none, which differs from `disabled`.

A plan holds no velocity or acceleration: a consumer derives them from the poses
and `interval_ns`. It has no free-form fields either: model-private values stay
with the model that produced them.

`EgoPlans` holds the plans of one planner, for example over an evaluation run.
Each `(scene_id, timestamp_ns)` pair appears once, so the plans come from one
source of Scenes. Its optional `PlanSource`
states what made the plans, each as a typed field: the method `name`, the model
or code `revision`, the `training_data`, the Scene fields the planner read
(`inputs`, by T4Scene field name, each once), and the model's `parameters`. Two
plan files can then be compared without asking their authors.

A plan can also carry `scene_sha256`, the SHA-256 of the stored Scene it was made
from. Scenes are written again when their producer is fixed; a scorer that holds
the Scene's digest refuses a plan made from another version of it.

Both SDKs validate these rules when encoding and decoding. See the
[Python guide](../python/README.md#return-a-plan-for-a-scene) and
[C++ guide](../cpp/README.md#choose-an-operation). What a plan is scored against,
and by which metrics, belongs to the evaluating tool.

## Tag sets

A `TagSet` holds one source's labels of one drive: intervals on the recording clock,
each with `key`/`value` tags, such as `lateral` / `turn_left`. It is a message of its
own, kept in its own file, never part of a Scene. A labelling tool that is re-run,
or whose vocabulary grows, writes a new set; Scene files and their content hashes
stay as they are.

An interval covers `[start_ns, end_ns)`; `end_ns == start_ns` is one instant. The
optional `key_ns` marks the moment that defines it. Intervals may overlap and need
no order, and one interval may span several Scenes, because the times are on the
recording clock rather than Scene rows. The schema fixes the shape, not the
vocabulary: `taxonomy_version` names the source's set of values. A key holds no
`:`, and neither keys nor values have surrounding whitespace, so each pair is a
valid `key:value` Scene tag. `vehicle_id` names the drive whose clock the times use.
`source` is the `AnnotationSequence.Source` enum (`HUMAN`, `ONLINE`, `AUTO_LABEL`) and
must not be `SOURCE_UNSPECIFIED`; the optional `producer` names the tool and version
that wrote the set.

`scene_tags(scene, scope)` gives a Scene the `key:value` tags of the intervals that
meet any of its times (`window`) or hold its decision anchor (`anchor`), first
appearance first, each once. The caller chooses the set of the Scene's drive; the
helper does not compare vehicle IDs. Python (`t4scene.data.tag_set`) and C++
(`<t4_scene/tag_set.hpp>`, codec in `<t4_scene/protobuf/tag_sets.hpp>`) apply the
same rules.

