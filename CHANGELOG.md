# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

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
