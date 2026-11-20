# Versioning and releases

## Release identifiers

Each release uses one version across the [Python package](pyproject.toml),
the [C++ SDK manifest](core/package.xml), and the
[ROS2 generator manifest](ros2/scene_generation/package.xml). The Git tag
adds a `v` prefix. For example, `v0.1.0` identifies the source for
`t4scene==0.1.0` and ROS2 package manifests with version `0.1.0`.

Python applications such as e2e-devkit and the Meta Repo lock the released
wheel in their Python environments. Autoware workspaces pin the commit behind
the same tag in their `.repos` file. Pin an exact commit when evaluating
changes ahead of a release. Publish corrections in a new version so that
existing pins continue to identify the same source and artifacts.

## Choose a version

T4Scene uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
During initial development (`0.x`), use a patch for backward-compatible fixes
and a minor release for new features or incompatible changes. From `1.0.0`
onward, use a major release for incompatible changes, a minor release for
compatible additions or deprecations, and a patch for compatible fixes.

Assess compatibility against the documented Python and C++ SDK interfaces,
the ROS2 generator API and configuration, and the
[Protobuf wire contract](core/proto/README.md). C++ compatibility is defined
at the source level. Build C++ dependents against the version they use.

For serialized Scenes, preserve the numbers and meanings of fields from
released schemas. Reserve the names and numbers of retired fields. A change
to units, coordinate frames, or missing-value semantics can affect stored
Scenes even when their bytes still parse. Document which releases can read
existing data and whether callers need to regenerate or convert it.

## Changelog

Record user-facing changes in [Unreleased](CHANGELOG.md#unreleased) as they
land. Group entries by their effect, using `Added`, `Changed`, `Deprecated`,
`Removed`, `Fixed`, or `Security` as applicable. For incompatible changes,
include the action callers need to take.

## Prepare a release

1. Set the release version in `pyproject.toml` and both `package.xml`
   manifests. Move the release entries from `Unreleased` to a section named
   for the version and release date (`YYYY-MM-DD`). Keep `Unreleased` at the top.
2. Build from a clean checkout of the release commit on `main`. Set up the
   [Python build tools](core/python/README.md#install-in-another-project), then
   run `python -m build` from the repository root. Verify the installed wheel
   in a fresh environment and check that its version matches the manifests.
3. Tag that commit `vX.Y.Z` and publish the tested wheel and its SHA-256 checksum
   in the GitHub Release. Use the matching changelog entry for the release notes.
   Use a team-accessible Python package source when distributing the wheel to
   applications that install from a hash-checked lockfile.
