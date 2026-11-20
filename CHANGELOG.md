# Changelog

This file records user-facing changes to T4Scene. See
[Versioning and releases](VERSIONING.md) for version and compatibility policy.

## Unreleased

### Added

- Python and C++ SDKs for constructing Scenes, selecting frames and windows,
  checking consumer data requirements, and exchanging data through one
  Protobuf schema.
- Optional Torch support for Python arrays and optional native Lanelet2 map
  exchange in Python and C++.
- A ROS2 Humble Scene generator with C++ and Python interfaces for live
  Autoware messages and rosbag2 recordings. Shipped presets cover online
  planning windows, offline training windows, and recording ranges.
- Source builds in Autoware workspaces. After `vcs import`, `colcon` can
  discover and build the C++ SDK and ROS2 generator in dependency order.

### Changed

- Standalone C++ source builds configure from `core/` with `cmake -S core`.
