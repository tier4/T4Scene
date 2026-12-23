# Versioning and releases

Git tags identify SDK releases. Each release provides Python distributions and
C++ SDK archives for the platforms listed in the release. Autoware workspaces
pin the release commit in their `.repos` manifest and build the C++ SDK and
ROS2 generator with colcon.

T4Scene uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
In the `0.x` series, use patches for compatible fixes and minor releases for
features or incompatible changes. From `1.0.0`, use major releases for
incompatible changes, minor releases for compatible additions or deprecations,
and patches for compatible fixes. Publish corrections as a new release.

## Compatibility

The version covers the documented Python and C++ APIs, ROS2 generator API and
configuration, and [Protobuf wire contract](t4scene/proto/README.md). Rebuild C++
consumers against the release they use. A C++ project can request one with
`find_package(t4scene X.Y CONFIG REQUIRED)`. A minor release may add build
dependencies. The [changelog](CHANGELOG.md) lists them and any changes needed
to build the affected packages.

Preserve the numbers and meanings of released Protobuf fields. When retiring
a released field, reserve its number and name. Treat changes to units,
coordinate frames, and missing-value semantics as compatibility changes.
For a wire break, record which versions can read existing Scenes and how
to migrate them.

CI checks every pull request against the latest release with buf's `FILE`
rules ([buf.yaml](buf.yaml)). CI compares both the PR and its base with that
release so that only newly introduced incompatibilities require a label and
changelog entry. For example, removing a released field breaks its generated Python
and C++ accessors even when the field number and name are reserved. A pull
request that intends such a change carries the `breaking-change` label and
records the change and its migration in the [changelog](CHANGELOG.md); the
check then passes with a warning. The label never excuses a comparison that
could not run: the check fails when the release schema cannot be built or the
changed schema does not compile.

## Changelog

Record upcoming user-facing changes under an `Unreleased` heading in the
[changelog](CHANGELOG.md).
Describe any migration a caller needs to perform.

## Prepare a release

1. Set the release version in [pyproject.toml](pyproject.toml) and all three
   package manifests, [`t4scene`](t4scene/package.xml),
   [`t4scene_generation`](ros2/t4scene_generation/package.xml) and
   [`t4scene_ros`](ros2/t4scene_ros/package.xml). Move the release
   entries under a heading with the version and date (`YYYY-MM-DD`). Run
   `python .github/scripts/check_versions.py vX.Y.Z` to confirm that the
   four manifests name the release.
2. Merge the release changes, then tag the release commit on `main` as
   `vX.Y.Z`. The [CI workflow](.github/workflows/ci.yml) checks the tag against
   the manifests, builds the Python distributions once, and tests the same
   wheel on Python 3.10 and 3.12. It builds downstream C++ consumers against
   the unpacked SDK on Ubuntu 22.04 and 24.04. A manual CI run on the release
   branch also creates candidate artifacts.
3. After the tag's CI run succeeds, download `release-python` and the
   `release-cpp-*` artifacts from that run. Collect their contents in one
   directory and run `sha256sum t4scene*.whl t4scene*.tar.gz > SHA256SUMS`.
   Attach the distributions, C++ archives, and `SHA256SUMS` to the GitHub
   Release. Use the version's changelog entry as the release notes.
4. Publishing the GitHub Release starts the
   [PyPI workflow](.github/workflows/publish-pypi.yml), which checks the attached
   wheel and source distribution against `SHA256SUMS` and uploads those same files.
   To publish an existing release or retry a failed upload, run the workflow
   manually from `main` with the release tag. Verify that a fresh environment
   can install the released version by name before updating downstream lockfiles.

### PyPI setup

The workflow uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/),
so the repository stores no PyPI token. Before the first upload:

1. Create a GitHub environment named `pypi` in the repository settings.
   Required reviewers there make each upload wait for approval.
2. On PyPI, add a pending publisher for the project `t4scene` with owner `tier4`,
   repository `T4Scene`, workflow `publish-pypi.yml` and environment `pypi`.
