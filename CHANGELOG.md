# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

- A workflow publishes each GitHub Release's Python wheel and source distribution
  to PyPI. See [Prepare a release](VERSIONING.md#prepare-a-release).

## 1.1.0 - 2026-12-17

### Standalone SDK

- The standalone Python and C++ SDKs can exchange a controller's timestamped
  steering and longitudinal targets as a `ControlOutput` Protobuf message.
  Use `ControlOutputs` with `ControlOutputMetadata` to store a sequence per Scene.
- `PlanningOutput` supports optional velocity, acceleration and front wheel angle
  targets. Pose-only plans remain valid. Upgrade readers before editing plans
  with motion targets, since older editable records discard unknown fields.
  Rebuild C++ consumers. If you unpack `PlanningOutput` with a five-name
  structured binding, switch to named field access to allow for new fields.
- Python callers can use `PlanningOutput.validate_batch(plans)` to check
  predictions across independent Scenes, including ones with the same timestamp.
- Python validation skips repeated tensor checks on nested records. The Python
  SDK also decodes OSM maps produced by its own exporter faster.
- Python's `T4Scene.reanchor()` transforms masked NumPy goal and start poses
  faster by reusing the mask for each pose.
- The C++ SDK prepares `LOCAL_METERS` OSM maps faster. Builds with
  `T4SCENE_WITH_MAPS=ON` now require the pugixml development package.

### ROS 2 integration

- [`t4scene_ros`](ros2/t4scene_ros/README.md) converts `Odometry`, `SteeringReport`,
  `AccelWithCovarianceStamped`, `Trajectory` and `Control` to and from T4Scene
  records in C++ and Python. The standalone SDK remains independent of ROS 2.
- `t4scene_generation` now uses `t4scene_ros` to decode odometry, steering
  and acceleration. Install `autoware_control_msgs` with the other message
  packages. Colcon builds the new dependency automatically. For a
  [CMake build](ros2/t4scene_generation/README.md#install-on-ros2-humble),
  install `t4scene_ros` before configuring the generator.
- Python's `SceneBuilder.open_bag()` accepts the same profile dictionary as
  the constructor. Python and C++ bag readers can subtract a fixed
  `clock_offset_ns` from measurement and receipt times. The default is zero.
  When using an offset, pass anchors and cutoffs on the resulting Scene clock
  and remove any manual time shift in the caller.
- The `online`, `range` and `window` generator presets now retain the latest
  observation for each traffic-light group for up to 300 ms, up from 200 ms.
  To keep the previous limit, set `resampling.traffic_lights.max_age_ns`
  to `200000000`.

## 1.0.0 - 2026-12-10

First stable release. From this version the documented Python and C++ APIs, the
ROS2 generator and its configuration, and the Protobuf wire contract follow
[semantic versioning](VERSIONING.md).

### Standalone SDK

- Breaking change (`breaking-change`): `ObjectSequence` represents packed object batches over time.
  `T4Scene.annotations` uses it for reference objects, their offsets,
  availability and observation times. When known, their origin is recorded once
  in `SceneMetadata.object_annotation_source`. Use `SIMULATOR` for ground
  truth exported from simulated world state. The v0.1.0 binary layout and Scene
  field name `annotations` (number 6) are preserved. For v0.1.0 Scenes with an
  empty ID, assign and persist a stable Scene ID before decoding, as shown in
  the [migration example](t4scene/proto/README.md#scene-representation).
  Update Python imports and C++ type references from v0.1.0 using these names.

  | v0.1.0 | v1.0.0 |
  | --- | --- |
  | `Annotations` | `Objects` |
  | `BoxAnnotations` | `BoxObjects` |
  | `CylinderAnnotations` | `CylinderObjects` |
  | `PolygonAnnotations` | `PolygonObjects` |
  | `AnnotationSequence` | `ObjectSequence` |
- Perception and planning exchange separate batches. Each batch requires
  `meta.scene_id` and can carry producer information. Perception uses
  measurement time and planning uses trajectory origin.
- The public object label catalog is append-only. A geometry group can also
  carry source-specific classes as masked uint32 `source_label` columns. The object
  annotation sequence stores the ID-to-name map once in `source_label_names`
  and preserves the producer’s IDs when packing multiple frames.
  Perception results share one vocabulary in `PerceptionOutputMetadata.source_label_names`.
- Whole-Scene tags retain the released `SceneMetadata.tags` field 3.
- A supplied `SceneMetadata.vehicle_id` must be nonempty in both SDKs. Omit it
  when the source does not identify the vehicle.
  [#52](https://github.com/tier4/T4Scene/pull/52)
- The Protobuf definitions use import paths under `t4_scene/protobuf/`, so files
  such as `common.proto` can coexist with other schemas in the same process.
  When generating bindings, use `t4scene/proto` as the include root and compile
  the [full set of definitions](t4scene/proto/README.md#build-and-codec-entry-points).
  In Python, import shared arrays from `common_pb2` and object geometry from `objects_pb2`.
  C++ consumers use the corresponding generated headers in `t4_scene/protobuf/`.
  The generated annotation message names follow the same table above. Their
  wire field numbers are preserved. [#52](https://github.com/tier4/T4Scene/pull/52)
- The optional `t4scene.autoware` module's `load_autoware_map(osm, projector_info)`
  loads an original Autoware Lanelet2 map, projected as Autoware does (MGRS,
  TransverseMercator with `scale_factor`, LocalCartesianUTM, LocalCartesian, or
  `local_x`/`local_y` for a local map), into `MapData`. `MapResourceStore.export_map`
  then produces the `MapResource`. A process receiving a resource that uses Autoware
  regulatory elements calls `t4scene.autoware.register_regulatory_elements()` first;
  the generic map and Protobuf modules no longer import the Autoware extension. See
  the [Python map guide](t4scene/python/maps.md#load-an-autoware-lanelet2-map).
- Python window decoding keeps only the selected bytes for sliced SDK time
  columns. Callbacks control the storage of sliced `model_data`.
  [#53](https://github.com/tier4/T4Scene/pull/53)
- The C++ Protobuf codec uses bulk copies for contiguous, unmasked,
  non-boolean numeric arrays on little-endian hosts.
  [#54](https://github.com/tier4/T4Scene/pull/54)
- Python's `ObjectSequence.from_frames()` accepts one-shot iterators.
  [#56](https://github.com/tier4/T4Scene/pull/56)
- Python validates long timestamp grids in chunks and polygon footprints in
  batches, and skips track ID uniqueness checks for sequences with no track
  ID columns. [#57](https://github.com/tier4/T4Scene/pull/57),
  [#58](https://github.com/tier4/T4Scene/pull/58),
  [#59](https://github.com/tier4/T4Scene/pull/59)

### ROS2 generation

- ROS builders write per-frame tracked-object annotations by default. Each
  `build_*_with_outputs` entry point also returns a separate result batch.
  Both APIs accept `include_annotations`. A window exports the measurement
  selected at its current row. A range exports each distinct selected
  measurement once.
- Tracked cylinders retain their observations when one or more dimensions are
  nonfinite. Each unavailable dimension is masked independently.
  [#29](https://github.com/tier4/T4Scene/pull/29)
- The online, window, and range presets use a 1 µs tolerance for tracked-object
  header timestamps in `resampling.annotations.timestamp_tolerance_ns`. This
  allows a slightly later observation to match a Scene row where the profile's
  visibility rules allow it. Regenerating a dataset can select a different
  observation near the sampling boundary. [#43](https://github.com/tier4/T4Scene/pull/43)
- A repeated tracked-object ID previously discarded the entire message.
  Live ingestion and bag replay now collapse exact copies. If entries differ,
  the one nearest in raw XY to the last eligible observation of the same ID
  wins. A tie or missing reference omits only that ID. Single-message
  conversions also collapse exact copies and still reject conflicting entries.
  [#47](https://github.com/tier4/T4Scene/pull/47)
- The `previous_per_group` traffic-light rule keeps one active update per group
  while sampling. Long ranges with no maximum age avoid retaining the full
  message history for each row. [#55](https://github.com/tier4/T4Scene/pull/55)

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
