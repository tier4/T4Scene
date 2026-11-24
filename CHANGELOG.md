# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

### Added

- The `t4scene` Python and C++ SDKs for constructing Scenes, selecting frames
  and windows, checking consumer data requirements, and exchanging data
  through one Protobuf schema.
- Optional Torch arrays in Python and native Lanelet2 map exchange in Python
  and C++.
- The `t4scene_generation` package for ROS2 Humble, with C++ and Python
  interfaces for live Autoware messages and rosbag2 recordings, including zstd
  file and message compression. Presets cover online planning windows, offline
  training windows, and recording ranges. All three retain tracked objects
  and include their valid polygon footprints.
- Standalone C++ builds with `cmake -S t4scene` and Autoware workspace builds with
  `vcs import` and `colcon`.
