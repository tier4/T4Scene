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

### Fixed

- Python composes the Scene-to-world registration using the precision of both
  inputs when reanchoring. Integer yaw inputs support signed angle differences.
- Planar ego constructors preserve rigid rotations for half-precision and integer
  yaw inputs and check the component count for poses, velocities and accelerations.
- Python and C++ preserve local displacements and rigid geometry when
  reanchoring Scenes from projected coordinates. Python also preserves point
  coordinates and polygon vertices under Torch autocast.
- Python accepts NumPy unsigned integer indices when selecting frames with
  traffic-light observations.
- The ROS2 generator accepts a persistent route first received after history
  pruning so its route and goal can appear in later Scenes.
- Python preserves the precision of both inputs to map alignment. C++ computes
  map alignment from the rigid rotation and translation blocks.
- Python preserves valid rigid geometry when reanchoring half-precision
  inputs or running under Torch autocast.
