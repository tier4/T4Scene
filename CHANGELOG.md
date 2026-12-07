# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

### Standalone SDK

- `ObjectSequence` represents packed object batches over time.
  `T4Scene.object_annotations` uses it for reference objects, their offsets,
  availability and observation times. When known, their origin is recorded once
  in `SceneMetadata.object_annotation_source`. The v0.1.0 binary layout and Scene
  field number 6 are preserved. Update Scene field access and JSON keys to the
  new name.
- `SceneMetadata.attributes` and `SceneOutput.attributes` carry independent
  string-to-string dictionaries for producer-defined descriptions.
- `SceneOutput` can be exchanged independently or attached at `scene.output`.
  Each snapshot is keyed by Scene ID and anchor timestamp and can carry one perception
  observation and one planning decision. Perception retains its measurement time.
  Planning uses its optional trajectory origin or defaults to the snapshot anchor.
- `PlanningOutput` holds candidate poses, pose spacing, optional scores and the turn
  decision. `SceneOutputs.outputs` exchanges a collection of perception or planning results
  keyed by input Scene and decision time. Evaluation runs keep model names and revisions.
- `SceneMetadata.label_taxonomy` declares one vocabulary for reference annotations
  and perception output. Omitting it selects the released object category IDs.
  The v1 vocabulary is shipped as YAML with both SDKs. Private vocabularies may
  carry a complete ID-to-name mapping in Scene metadata.
- `PerceptionOutput` carries detected objects and optional label and existence
  probabilities. The ROS generator now writes tracked-object observations to
  `scene.output.perception_output`. Update planner adapters reading online detections
  to use `scene.current_frame.perception_output.objects`. Ground-truth
  annotations remain available independently on the same Scene.
- Breaking change (`breaking-change`): `SceneMetadata.tags` is a list of key/value tags. Each tag applies
  to the entire Scene, one instant (`at_ns`), or a half-open interval. Scene metadata may also
  carry a tag vocabulary version and a plain-text description of its keys and values. Both SDKs read the v0.1.0
  string column (now reserved field 3) and split each label at its first colon. New writers
  use field 5. Upgrade readers before writing structured tags. For example,
  `weather:rain` becomes a sample tag with key `weather` and value `rain`.
- The generated protobuf definitions are split across `common.proto`,
  `objects.proto`, `output.proto`, and `t4_scene.proto`.
  Compile the full set when generating your own bindings. In Python import
  shared arrays from `common_pb2` and object geometry from `objects_pb2`.
  C++ consumers use the corresponding generated headers in `t4_scene/protobuf/`.
  The geometry messages are now `Objects`, `BoxObjects`, `CylinderObjects` and
  `PolygonObjects`. Their wire field numbers are preserved. The Python and C++
  record APIs retain the earlier annotation names as aliases.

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
