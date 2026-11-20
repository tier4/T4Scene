# Changelog

See [Versioning and releases](VERSIONING.md) for release identifiers and
compatibility.

## Unreleased

### Added

- Python and C++ SDKs for constructing Scenes, selecting frames and windows,
  checking consumer data requirements, and exchanging data through one
  Protobuf schema.
- Optional Torch arrays in Python and native Lanelet2 map exchange in Python
  and C++.
- A ROS2 Humble Scene generator with C++ and Python interfaces for live
  Autoware messages and rosbag2 recordings. Shipped presets cover online
  planning windows, offline training windows, and recording ranges.
- Standalone C++ builds with `cmake -S core` and Autoware workspace builds with
  `vcs import` and `colcon`.
