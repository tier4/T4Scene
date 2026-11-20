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
  file and message compression. Shipped
  presets cover online planning windows, offline training windows, and
  recording ranges.
- Standalone C++ builds with `cmake -S t4scene` and Autoware workspace builds with
  `vcs import` and `colcon`.

### Changed

- The Protobuf package is now `t4scene` and the schema is
  `t4scene_exchange.proto`. Existing binary payloads with the current field
  layout remain readable. Regenerate bindings, rebuild consumers of generated
  C++ types, and update any stored Protobuf type names or type URLs.
- The ROS2 online preset omits polygon footprint vertices and retains the
  tracked objects. Set `resampling.annotations.options.polygon_footprints`
  to `true` to include the footprints.
