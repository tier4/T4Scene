# ML-Planner input adapter

This optional extension converts a 10 Hz T4Scene window into the feature
tensors for the ML-Planner 7.0 vehicle model. It supports the model with
four-value lane boundary points and `route_waypoints`. It does not build a Scene
from topics, run a model, supply diffusion noise, or decode a plan.

Use the same T4Scene revision for the core SDK and the extension. Install
only the package you need. The core SDK does not depend on either adapter.

## Python for training and evaluation

The optional native module calls the same C++ converter as the deployed library.
Build it with `-DT4SCENE_ML_PLANNER_WITH_NATIVE=ON`, a map-enabled C++ SDK
(`-DT4SCENE_WITH_MAPS=ON`), and the same Python ABI as your runtime. A ROS 2
Humble environment with pybind11 2.12 or later and the Lanelet2 Autoware regulatory-element
library is sufficient. It does not need the Autoware planner workspace.
The following dependencies are needed only for this optional build. Use the
pip version of pybind11 on Humble because its apt version does not support NumPy 2.

```shell
sudo apt install ros-humble-ament-cmake-python ros-humble-autoware-lanelet2-extension \
  python3-dev
python -m pip install 'pybind11>=2.12'
```

From an already sourced, map-enabled T4Scene install, build and install the
optional target in the same overlay. From the T4Scene source checkout run:

```shell
colcon build --packages-up-to t4scene_ml_planner \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DT4SCENE_WITH_MAPS=ON \
  -DT4SCENE_ML_PLANNER_WITH_NATIVE=ON \
  -DPython3_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
source install/local_setup.bash
python -m pip install . './extensions/ml_planner[torch]'
```

For NumPy-only evaluation, omit the `torch` extra and use `backend="numpy"`.
The pip package supplies the wrapper, not the compiled C++ module. For Git
dependencies, pin both Python distributions and the native build to the same
full commit. Append `#subdirectory=extensions/ml_planner` to the
`t4scene-ml-planner` Git URL.

```python
from t4scene_ml_planner import build_inputs, prepare_map

map_context = prepare_map(scene.map)
inputs = build_inputs(scene, map_context=map_context)
batch = {name: value.unsqueeze(0) for name, value in inputs.tensors.items()}
```

For a differentiable rollout, keep the simulated ego poses, velocities,
angular velocities and steering as Torch tensors when updating the Scene.
The optional adapter propagates first-order gradients to those four fields.
Track and map selection, timestamps, categories and masks are held fixed during
backward. Other Scene fields, including map geometry and recorded objects, are
constants. Grad-enabled calls reject continuous fixed inputs that request
gradients. A stored `model_data` snapshot is not used as input to this adapter.

`prepare_scene` can reuse a native snapshot of a fixed observation window
across several ego updates. Rebuild that snapshot whenever anything other than
the four continuous ego columns changes. The native module evaluates on CPU and
returns Torch results on the ego input device. GPU callers incur transfers at
this boundary.

## C++ for deployment

Import the pinned T4Scene repository into the Autoware workspace. Build the
`t4scene_ml_planner` ament package after `t4scene`. It does not depend on a
planner node, Torch or inference runtime.

```shell
colcon build --packages-up-to t4scene_ml_planner \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DT4SCENE_WITH_MAPS=ON
```

Declare `t4scene_ml_planner` as a package dependency. In CMake, use
`find_package(t4scene_ml_planner REQUIRED)` and link against
`t4scene::ml_planner`. Include
`<autoware/ml_planner/preprocessing/scene_input_builder.hpp>` and call
`build_map_context` once for the resolved Lanelet2 geometry, then
`build_scene_input` on each Scene in the `autoware::ml_planner::preprocess`
namespace. The C++ API returns raw tensors. Apply `normalize_input_data`
before inference. The default build does not compile the Python binding, tape
or backward pass and has no Torch dependency.

## Input contract

Each window needs a loaded Lanelet2 map, a preferred route, a goal and a
current ego pose with vehicle shape and 30 history steps. Supply Scene and map
registrations even if both are identity. Map contexts are independent of the
per-window registration. Reuse a context for windows that share the same
immutable Lanelet2 geometry.

The adapter infers future signals from observations through the
decision anchor by default. Use recorded mode only when the Scene supplies
80 future steps. Recorded mode uses future data for traffic lights only.
History gaps, masks and unselected slots are handled according to the model
contract. See the [tensor names, shapes and scales](python/t4scene_ml_planner/contract.json).

The tests compare the installed C++/Python entry points against vehicle
preprocessing fixtures, and check the gradient against finite differences.
After building the native module and installing the wrapper with Torch, run
`T4SCENE_REQUIRE_NATIVE=1 python -m pytest extensions/ml_planner/tests`.
