# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

### Standalone SDK

- A planner can return its trajectories as an `EgoPlan`: `[K,N,3]` candidate
  poses in the vehicle axes of a Scene's decision anchor, keyed by `scene_id`
  and the anchor time (`timestamp_ns`, required: a message without it is
  refused, since zero is a valid anchor), with the pose spacing stated in the
  message. `scene_id` is unique within one source, so an `EgoPlans` holds the
  plans of one source of Scenes and callers scope lookups across sources. A plan can
  also carry a turn-indicator decision and the digest of the stored Scene it
  was made from. `EgoPlans` holds the plans of one planner, with a typed
  `PlanSource` (method, revision, training data, Scene inputs read, parameter
  count). These are new Protobuf messages with Python
  (`t4scene.data.plan`) and C++ (`<t4_scene/plan.hpp>`) records. Scenes are
  unchanged. See the [plan contract](t4scene/proto/README.md#ego-plans).
- Annotation groups can carry each object's `label_probabilities` and
  `existence_probabilities` (optional float64 `[N]` in [0, 1]), so a tracker's or
  an auto-labeler's confidence travels with its boxes. Existing Scenes remain
  readable. See [Object confidence](t4scene/proto/README.md#object-confidence).
- A Scene can state who made its annotations (`AnnotationSequence.source`:
  human, online perception output, or an offline auto-labeler), each object's
  source class name (`class_names`, beside the public `labels`), and the vehicle
  that recorded it (`SceneMetadata.vehicle_id`). See
  [Annotation source and classes](t4scene/proto/README.md#annotation-source-and-classes).
- Time-ranged labels of a drive as their own message, `TagSet` (`TagInterval`,
  `Tag`), kept in their own file instead of a Scene: a label update writes a new
  set and leaves Scene files unchanged. `scene_tags(scene, scope)` projects the
  intervals that meet a Scene, or hold its anchor, onto its `key:value` tags, in
  Python (`t4scene.data.tag_set`) and C++ (`<t4_scene/tag_set.hpp>`). Scenes are
  unchanged. `TagSet.source` is the `AnnotationSequence.Source` enum (`HUMAN`,
  `ONLINE`, `AUTO_LABEL`): who made the labels, and never `SOURCE_UNSPECIFIED`.
  The optional `producer` holds the tool and version that wrote the set. See
  [tag sets](t4scene/proto/README.md#tag-sets).
- Breaking change (`breaking-change` label): the Protobuf schema is split into
  three files of the same package, `t4scene.protobuf`. `common.proto` now holds
  `NumericArray`, `OptionalString`, `StringColumn`, `Vector3`, `Matrix3x3`,
  `Pose2D` and `RigidTransform3D`; `ego_plan.proto` holds `EgoPlan`, `EgoPlans`
  and `PlanSource`; `t4_scene.proto` keeps the Scene messages and imports
  `common.proto`. Message names, package and field numbers are unchanged, so
  serialized Scenes, plans and tag sets read as before. Generated bindings move:
  - Python: the messages are attributes of their own generated module. Replace
    `t4_scene_pb2.NumericArray` (and the other shared messages above) with
    `common_pb2.NumericArray`, and `t4_scene_pb2.EgoPlan`, `EgoPlans` and
    `PlanSource` with `ego_plan_pb2.EgoPlan` and so on. Import them with
    `from t4scene.protobuf import common_pb2, ego_plan_pb2`. The `t4scene.protobuf`
    functions and `t4scene.data` types are unchanged; `t4_scene_pb2` still holds
    every other message.
  - C++: namespaces and class names are unchanged. Generated code is in
    `t4_scene/protobuf/common.pb.h`, `ego_plan.pb.h` and `t4_scene.pb.h`; code that
    includes only `t4_scene.pb.h` still sees the shared messages, and code that
    uses `EgoPlan`, `EgoPlans` or `PlanSource` includes
    `<t4_scene/protobuf/ego_plan.pb.h>` (or `plans.hpp` / `messages.hpp`).
    Projects that compile the `.proto` files themselves use all three, with
    `-I` at their directory (installed under `share/t4scene`).
- The optional `t4scene.autoware` module's `load_autoware_map(osm, projector_info)`
  loads an original Autoware Lanelet2 map, projected as Autoware does (MGRS,
  TransverseMercator with `scale_factor`, LocalCartesianUTM, LocalCartesian, or
  `local_x`/`local_y` for a local map), into `MapData`. `MapResourceStore.export_map`
  then produces the `MapResource`. A process receiving a resource that uses Autoware
  regulatory elements calls `t4scene.autoware.register_regulatory_elements()` first;
  the generic map and Protobuf modules no longer import the Autoware extension. See
  the [Python map guide](t4scene/python/maps.md#load-an-autoware-lanelet2-map).

## 0.1.0 - 2026-12-02

### Standalone SDK

- Python and C++ Scenes can carry optional ego position covariance
  (`EgoSequence.position_covariances_3d`, `[T,3,3]` in Scene axes and m²) and
  route start poses (`T4Scene.start_poses_3d`, `[T,4,4]`). Both follow frame
  selection, slicing, and reanchoring. Existing Protobuf Scenes remain readable.
  Consumers can request the new `start` field, and the generator reads the
  observations from odometry and route messages. [#25](https://github.com/tier4/T4Scene/pull/25)
- Python's `T4Scene.from_proto(message, rows=(start, stop))` decodes and validates
  the selected window. Pass `slice_model_data` when slicing a nonempty
  `model_data` payload. Decoding also shares repeated camera calibration arrays.
  [#23](https://github.com/tier4/T4Scene/pull/23)

### ROS2 generation

- The online, window, and range presets select routes by receipt time and
  retain tracked-object batches for up to 1 s. A republished route can take
  effect again with its original header stamp. C++ callers can retrieve the
  selected ROS route and read the history retention from the profile. For
  recordings whose receipt clock differs from the odometry clock, see the
  [measurement-time option](ros2/t4scene_generation/configs/README.md#select-the-active-route).
  [#14](https://github.com/tier4/T4Scene/pull/14)
- Traffic-light messages with interleaved or equal stamps are admitted under
  `received_monotonic`. The three presets use `previous_per_group` with a
  200 ms limit. Each group retains its own measurement stamp, and the last
  arrival wins for repeated observations of a group at the same stamp.
  [#18](https://github.com/tier4/T4Scene/pull/18), [#19](https://github.com/tier4/T4Scene/pull/19),
  [#20](https://github.com/tier4/T4Scene/pull/20)
- `build_recorded_window()` applies a receipt cutoff to history and current
  inputs and reads future labels from the full recording. Regenerating a
  dataset can exclude late observations from the decision inputs. C++ callers
  can retrieve the selected ROS route with the recorded window.
  `observation_timestamps_ns()` and `odometry_positions()` expose accepted
  observations before resampling. Bag reading handles the receive-timestamp
  fields available on Humble and Jazzy. [#16](https://github.com/tier4/T4Scene/pull/16)
- Readers can opt into legacy vehicle box expansion per recording, and
  `convert_tracked_objects()` can transform sensor-frame messages. Python
  builders accept a profile dictionary, and C++ builders accept YAML text.
  The `previous` and `previous_per_group` rules accept a forward timestamp
  tolerance in nanoseconds, with a default of zero. Range profiles can omit
  the fixed first-row, reference-input, and visibility settings.
  [#21](https://github.com/tier4/T4Scene/pull/21)

## 0.0.0 - 2026-11-24

Initial release of T4Scene.

- Construct and validate driving Scenes in Python and C++. Select frames or
  time windows and express observations in local coordinates.
- Exchange Scene snapshots between Python and C++ through a shared Protobuf
  schema. Transfer Lanelet2 geometry as a separate resource that multiple
  Scenes can reference.
- Work with NumPy arrays and optional Torch tensors in the Python SDK.
- Generate Scenes on ROS2 Humble from live Autoware messages or rosbag2
  recordings. Included presets cover online planning windows, offline
  training windows, and recording ranges.
