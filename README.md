# T4Scene

T4Scene is a Python and C++ library for exchanging autonomous-driving scenes.
A planner, training pipeline or evaluation tool can work with the same vehicle
motion, tracked objects, routes, traffic lights, maps and sensor observations.
Applications supply the observations. T4Scene gives them a shared representation
in memory and a Protobuf format for saving or transferring a snapshot.
The core SDK runs in standalone Python and C++ environments. The ROS2 Scene
generator converts Autoware inputs into the same Scene representation.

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

## Use T4Scene in your project

| Task | Guide |
| --- | --- |
| Install a wheel or declare a Python dependency, use Torch arrays or exchange native maps | [Python package](core/python/README.md) |
| Install the C++ SDK and build a standalone application with `find_package(t4scene)` | [C++ package](core/cpp/README.md) |
| Build within Autoware, convert ROS2 messages or read a rosbag | [Autoware workspace](ros2/scene_generation/cpp/README.md#build-in-an-autoware-workspace) · [ROS2 Scene generation](ros2/scene_generation/README.md) |
| Interpret timestamps, coordinates, missing values and map references on the wire | [Protobuf format](core/proto/README.md) |
| Run tests or find executable examples | [Python](core/python/README.md#run-the-tests) · [C++](core/cpp/README.md#run-the-tests) · [Python/C++ exchange](core/tests/README.md) |

## Check changes

For local Ruff and workflow checks, install the optional pre-commit hooks.

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

The `ci` job in [GitHub Actions](.github/workflows/ci.yml) summarizes static
checks and all test jobs. Set `ci` as the required status check in the GitHub
ruleset for the protected branch. Test jobs upload any generated JUnit reports.
Required exchange and ROS2 Python suites fail if any selected test skips.

## Releases

See [Versioning and releases](VERSIONING.md) for compatibility and release
procedures, and [Changelog](CHANGELOG.md) for changes that affect callers.

Copyright TIER IV, Inc. Distributed under the [Apache License 2.0](LICENSE).
