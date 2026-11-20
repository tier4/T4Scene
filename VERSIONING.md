# Versioning and releases

A release ties a Python wheel and a source commit to the same version. Python
projects pin the package version. Autoware workspaces pin the commit behind
the corresponding tag in their `.repos` file. For example, `t4scene==0.1.0`
and the commit tagged `v0.1.0` identify the same release.

T4Scene uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
In the `0.x` series, use patches for compatible fixes and minor releases for
features or incompatible changes. From `1.0.0`, use major releases for
incompatible changes, minor releases for compatible additions or deprecations,
and patches for compatible fixes. Publish corrections as a new release.

## Compatibility

The version covers the documented Python and C++ APIs, ROS2 generator API and
configuration, and [Protobuf wire contract](t4scene/proto/README.md). Rebuild C++
consumers against the release they use.

Preserve the numbers and meanings of released Protobuf fields. Reserve the
numbers and names of retired fields. Treat changes to units, coordinate
frames, and missing-value semantics as compatibility changes. For a wire
break, record which versions can read existing Scenes and how to migrate them.

## Changelog

Record user-facing changes under [Unreleased](CHANGELOG.md#unreleased).
Describe any migration a caller needs to perform.

## Prepare a release

1. Set the release version in [pyproject.toml](pyproject.toml) and both
   package manifests, [`t4scene`](t4scene/package.xml) and
   [`t4scene_generation`](https://github.com/tier4/T4Scene/blob/main/ros2/t4scene_generation/package.xml). Move the
   release entries under a heading with the version and date (`YYYY-MM-DD`).
   Keep `Unreleased` at the top of the changelog.
2. Build from a clean checkout of the release commit on `main`. Set up the
   [Python build tools](t4scene/python/README.md#install-in-another-project), then
   run `python -m build` from the repository root. Verify the installed wheel
   in a fresh environment and check that its version matches the manifests.
3. Tag that commit `vX.Y.Z` and publish the tested wheel and its SHA-256 checksum
   in the GitHub Release. Use the changelog entry as the release notes.
