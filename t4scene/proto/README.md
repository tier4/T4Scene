# T4Scene wire contract

The schema defines how Python and C++ exchange Scenes, including units,
coordinates, timestamps, and missing values. All messages share the package
`t4scene.protobuf`. The Scene is defined in [t4_scene.proto](t4_scene.proto).
[common.proto](common.proto) holds arrays and coordinates, and
[objects.proto](objects.proto) holds grouped object geometry. [annotations.proto](annotations.proto)
defines the reference object sequence carried by a Scene.
[planning_output.proto](planning_output.proto) and [perception_output.proto](perception_output.proto)
define the outputs of planners and perception systems. [scene_output.proto](scene_output.proto)
groups these results for one decision anchor.

The fully qualified Scene message name is `t4scene.protobuf.T4Scene`.

## Build and codec entry points

Python installation from the repository root generates bindings and type stubs:

```bash
python -m pip install .
```

Import the generated message modules with `from t4scene.protobuf import t4_scene_pb2`
for the Scene, `planning_output_pb2` for plans and `common_pb2` for the shared messages,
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
| Object annotations | Packed box/cylinder/polygon columns, temporal offsets/availability and nullable IDs. |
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

## Object labels and perception output

`T4Scene.object_annotations` holds the reference object sequence. Its `values` store
grouped geometry and integer labels. Its offsets, frame availability, observation
times and source all belong to that object sequence. A missing object sequence
means the Scene has no object annotations. In a present sequence,
`available[i] = false` means frame i has no object annotation. A known frame
can contain zero objects.

Object annotations use the same binary field number (6) and nested layout as
v0.1.0. Generated bindings now expose `object_annotations`, with ProtoJSON
name `objectAnnotations`. In Python use `scene.object_annotations` for the full
sequence and `scene.frame_at(i).annotations` for the objects at one frame.

The optional
`output.perception_output` block can coexist with it. There is one row per Scene grid
time. An absent row means no observation. A present output with an empty objects
batch means the detector observed zero objects. The observation timestamp is
`objects.timestamp_ns` on the recording clock, and all positions are in Scene
axes. The optional label and existence probability columns each have one float64
per object in box, cylinder, then polygon order. Mask unknown values. Known
probabilities range from zero to one.

All object labels in a Scene, including perception and camera annotations, use
one vocabulary from `scene_metadata.label_taxonomy`. The default is
[`t4scene/perception-labels@1`](../taxonomy/perception-labels-v1.yaml), with
the IDs used in v0.1.0. The `version` field identifies an externally managed
vocabulary. An empty mapping uses the vocabulary by reference. A producer can embed the complete ID-to-name mapping once for a
private vocabulary. Remap detector classes before combining them with reference
labels from a different vocabulary. In particular, two IDs with the same numeric
value in separate source vocabularies can mean different things. A standalone
perception message uses the vocabulary of its accompanying Scene metadata.

```python
from t4scene import SceneMetadata
from t4scene.data.objects import LabelTaxonomy

metadata = SceneMetadata(
    "clip-01", label_taxonomy=LabelTaxonomy("warehouse/objects@2", {1: "forklift", 2: "cart"})
)
assert metadata.label_taxonomy.name_for(2) == "cart"
```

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

A `SceneOutput` can be exchanged on its own or attached at `T4Scene.output`.
Its `scene_id` and `timestamp_ns` identify the input sample and decision anchor
within a source. For embedded output these must match the Scene. When reading a
standalone perception sequence, use the corresponding input window for its row
times, coordinate frame and label taxonomy.

The two output fields are independently optional. `perception_output` spans the
input window. `planning_output` holds candidate ego trajectories from the anchor.
Slicing around that anchor keeps the decision and selects the perception rows in
the window. Selecting a different anchor drops the original planning decision.
`EgoPlan` and `EgoPlans` also exchange the same planning payload on its own or
in a collection.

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
per source.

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
source of Scenes. Its optional `PlanSource` gives the method name and optional revision.

Both SDKs validate these rules when encoding and decoding. See the
[Python guide](../python/README.md#return-a-plan-for-a-scene) and
[C++ guide](../cpp/README.md#choose-an-operation). What a plan is scored against,
and by which metrics, belongs to the evaluating tool.

## Tag sets

`SceneMetadata.tags` holds structured key/value pairs. Entries in `sample` apply
to the whole sample. Each entry in `intervals` carries its own pairs and
recording-clock range `[start_ns, end_ns)`. Equal endpoints represent one
instant. An optional `key_ns` marks a representative time within the range.
For a lane change from 10 s to 15 s, the producer can mark the lane crossing
at 13 s. For an instant, a supplied `key_ns` must equal both endpoints.
The SDK's `scene_tags` query uses the endpoints and returns whole-sample labels plus the
intervals overlapping the requested window or containing its anchor.

Keys and values are free-form strings. `SceneMetadata.tag_taxonomy.version`
identifies a vocabulary such as `team/driving-events@2`. Its optional
`description` can explain the keys and their values directly, for example,
“maneuver=lane_change means that the ego vehicle crossed into an adjacent lane.”
Omit the entire tag taxonomy for free-form tags. When present, it requires a nonempty version.
Vehicle and recording identities are available on the enclosing Scene metadata.
