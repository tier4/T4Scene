# ML-Planner input adapter

Convert a T4Scene decision window to the 16 unbatched `float32` features for the
ML-Planner 7.0 vehicle model, including `route_waypoints` and four-value lane
boundary points. Use a 0.1 s grid with the current ego pose and at least 30
history rows, a loaded Lanelet2 map, a preferred route and a goal. Scene and map
registrations are applied per window. Supply identity registrations when they
already share a world frame.

The C++ converter owns feature selection, coordinate transforms and
normalization. It does not collect ROS messages, run inference, generate
diffusion noise or read cached `model_data`. The Python interface returns
NumPy arrays from that same C++ library.

## C++ in Autoware

Import T4Scene into the workspace and build the `t4scene_ml_planner` package.
The default build does not install the Python interface.

```sh
colcon build --packages-up-to t4scene_ml_planner --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Declare a dependency on `t4scene_ml_planner`. In CMake, use
`find_package(t4scene_ml_planner REQUIRED)` and link `t4scene::ml_planner`.
Include `<autoware/ml_planner/preprocessing/scene_input_builder.hpp>` and call
`build_map_context` once per immutable Lanelet2 map. Pass that context and the
native Scene to `build_scene_input`, both in
`autoware::ml_planner::preprocess`. The result contains feature tensors,
selected track IDs and the ego-to-map transform. The C++ entry point returns
raw features. Call `normalize_input_data` before inference.

## Python for evaluation

On ROS 2 Humble, install the base build dependencies plus
`ros-humble-ament-cmake-python`, `ros-humble-autoware-lanelet2-extension` and
`python3-dev`. Use a Python environment matching the native module's ABI.
The Lanelet2 extension registers Autoware map types for loading OSM geometry.
An Autoware Universe or ML-Planner node build is not needed.

From a T4Scene checkout in the workspace, build with the system Python so ament
can import its ROS build dependencies. Use your evaluation environment's Python
for pip and the installed adapter.

```sh
python -m pip install '.[maps]' 'pybind11>=2.12'
colcon build --packages-up-to t4scene_ml_planner --cmake-args \
  -DCMAKE_BUILD_TYPE=Release -DT4SCENE_WITH_MAPS=ON \
  -DT4SCENE_ML_PLANNER_WITH_PYTHON=ON \
  -DPython3_EXECUTABLE=/usr/bin/python3 \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
source install/local_setup.bash
```

```python
from t4scene_ml_planner import SceneInputBuilder

builder = SceneInputBuilder(scene.map)
result = builder.build(scene)
batch = {name: array[None, ...] for name, array in result["tensors"].items()}
```

Reuse the builder for windows with the same immutable map geometry. Builder
initialization uses temporary OSM files to transfer the map to its C++ context.
Subsequent calls serialize each window in memory and apply its own registration.
The Python binding normalizes the features by default. Pass `normalize=False`
for raw features.

Set `validate=False` only for windows that have already passed SDK scene
validation. This skips the Python SDK check, not the converter's input checks.

Both interfaces infer future traffic-light features from observations through
the decision anchor by default. Select `TrafficLightFuture.Recorded` in C++ or
`TrafficLightFuture.RECORDED` in Python to use 80 recorded future rows for traffic
lights. Other inputs do not read those future rows.

The adapter uses the signal batch timestamp for every element in the batch.
Element timestamps, when present, must match that batch timestamp. The ROS 2
generator supplies this shared timestamp for each message.
