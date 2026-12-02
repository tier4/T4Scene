# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

- A Scene can carry the covariance of the ego position and the pose a route
  starts from. `EgoSequence.position_covariances_3d` is `[T,3,3]` in Scene axes
  and m², and `T4Scene.start_poses_3d` is `[T,4,4]` like `goal_poses_3d`.
  Both are optional, come last in their records, follow `slice_time()`, `frame_at()` and `reanchor()` in
  Python and C++, and use new Protobuf field numbers, so existing Scenes read
  unchanged. `start` is a new consumer requirement name. The ROS2
  generator fills both from `nav_msgs/Odometry.pose.covariance` and
  `LaneletRoute.start_pose`; see
  [ROS2 inputs](ros2/t4scene_generation/configs/README.md#ros2-inputs).
- `T4Scene.from_proto(message, rows=(start, stop))` decodes one window of a
  stored Scene without decoding or validating its other rows; `slice_model_data` cuts a
  nonempty `model_data` payload to the window. Decoding also
  shares the arrays of a camera calibration that repeats across rows. See
  [reading a Scene back](t4scene/python/README.md#save-a-scene-and-read-it-back).
- ROS2 readers can opt into legacy vehicle box dimensions per recording.
  `convert_tracked_objects()` also accepts a transform for sensor-frame messages.
- ROS2 generation profiles can be supplied as a dictionary to the Python
  builder. The `previous` and `previous_per_group` rules accept a forward
  timestamp tolerance in nanoseconds, with a default of zero. Range profiles
  can omit the fixed first-row, reference-input, and visibility settings.
- The ROS2 generator can build a recorded window with a receipt cutoff for
  history and current inputs and the full recording for future labels.
  Regenerating a dataset with `build_recorded_window()` can exclude late
  observations that earlier exports used as inputs. C++ callers can also get
  the original route selected for the current row.
- `observation_timestamps_ns()` and `odometry_positions()` expose accepted
  observations before resampling for checking source coverage and travel distance.

- ROS2 generation presets select routes by receipt time, so a re-published
  route can become active again even when its header stamp is unchanged.
  For recordings with different receipt and odometry clocks, see
  [route selection](ros2/t4scene_generation/configs/README.md#select-the-active-route)
  for the measurement-time option.
- The online, training, and range presets hold tracked-object batches for
  up to 1 s instead of 200 ms.
- `received_monotonic` no longer rejects traffic-light messages with an older
  or repeated stamp. Several recognizers can publish the topic, and the
  online preset dropped the messages of all but the latest one.
- Traffic lights support `previous_per_group`, and the three presets use it.
  A row holds every group's latest observation within the limit. `previous`
  kept one message and lost the groups of every other publisher.
- A C++ node can get the selected ROS route with its Scene and size its
  history buffer from the generation profile. See the
  [online C++ guide](ros2/t4scene_generation/cpp/README.md#build-an-online-planning-window).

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
