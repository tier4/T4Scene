# T4Scene

T4Scene is a Python and C++ library for exchanging autonomous-driving scenes.
A planner, training pipeline or evaluation tool can work with the same vehicle
motion, tracked objects, routes, traffic lights, maps and sensor observations.
Applications supply the observations. T4Scene gives them a shared representation
in memory and a Protobuf format for saving or transferring a snapshot.
A planner returns its trajectories in the same format, keyed to the Scene it read.

The Python and C++ SDKs run without ROS 2. For ROS 2 applications,
[`t4scene_ros`](ros2/t4scene_ros/README.md) converts ego observations, plans
and control commands to and from individual messages.
[`t4scene_generation`](ros2/t4scene_generation/README.md) uses the same ego
conversions to build Scenes from live topics and recorded bags.

A Scene holds observations on a regular time grid. A planner window marks its
decision frame with the current index. A recording range starts at index zero.
Each component can carry its own observation time. A producer can supply the
components it has, and a consumer can select the current frame or read the
surrounding history.

## Try a Scene in Python

From a checkout of this repository, install the package into a Python 3.10+
virtual environment. The base installation includes NumPy, Protobuf and Shapely.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

This example records the vehicle velocity at two frames 100 ms apart, then reads
the current observation back from a Protobuf snapshot.

```python
import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene.protobuf import t4_scene_pb2

scene = T4Scene(
    SceneMetadata("drive-01"),
    timestamps_ns=np.array([0, 100_000_000], dtype=np.int64),
    current_index=1,
    ego=EgoSequence(velocities_3d=np.array([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]])),
)
payload = scene.to_proto().SerializeToString()
restored = T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(payload))

print(restored.current_frame.ego_status.ego_velocity_3d.tolist())
# [5.0, 0.0, 0.0] in Scene coordinates, m/s
```

A `T4Scene` describes one input and carries whole-Scene tags in its metadata.
Store each module's results separately as `PerceptionOutputs`, `PlanningOutputs`
or `ControlOutputs`. Each batch identifies its input by `meta.scene_id` and
can use its own decision or measurement times.

## Use T4Scene in your project

| Task | Guide |
| --- | --- |
| Install a wheel or declare a Python dependency, use Torch arrays or exchange native maps | [Python package](t4scene/python/README.md) |
| Install the C++ SDK and build a standalone application with `find_package(t4scene)` | [C++ package](t4scene/cpp/README.md) |
| Convert a ROS 2 or Autoware message in C++ or Python | [Message conversions](ros2/t4scene_ros/README.md) |
| Build a Scene from ROS 2 topics or a rosbag | [Autoware workspace](ros2/t4scene_generation/cpp/README.md#build-in-an-autoware-workspace) · [Scene generation](ros2/t4scene_generation/README.md) |
| Interpret timestamps, coordinates, missing values and map references on the wire | [Protobuf format](t4scene/proto/README.md) |
| Run tests or find executable examples | [Python](t4scene/python/README.md#run-the-tests) · [C++](t4scene/cpp/README.md#run-the-tests) · [Python/C++ exchange](t4scene/tests/README.md) |

## Check changes

For local Ruff and workflow checks, install the optional pre-commit hooks.

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

The Protobuf schema is checked with [buf](https://buf.build/docs/) 1.75.0
([buf.yaml](buf.yaml)): lint, formatting and, on pull requests, compatibility
with the latest release. The pre-commit hooks above build buf for lint and
formatting. With buf on `PATH`, run the following commands to lint, format
and list differences from the release. On a PR, CI filters out compatibility
findings already present on the target branch.

```bash
buf lint
buf format --diff --exit-code
buf breaking --against ".git#tag=$(git describe --tags --abbrev=0 --match 'v[0-9]*'),subdir=t4scene/proto"
```

The [CI workflow](https://github.com/tier4/T4Scene/blob/main/.github/workflows/ci.yml) runs static checks and tests and
uploads JUnit test reports.

## Releases

See [Versioning and releases](VERSIONING.md) for compatibility and release
procedures, and [Changelog](CHANGELOG.md) for changes that affect callers.

Copyright TIER IV, Inc. Distributed under the [Apache License 2.0](LICENSE).
