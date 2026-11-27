# ML-Planner input adapter

Convert a T4Scene decision window to the 16 unbatched `float32` features for the
ML-Planner 7.0 vehicle model, including `route_waypoints` and four-value lane
boundary points. Use a 0.1 s grid with the current ego pose and at least 30
history rows, a loaded Lanelet2 map, a preferred route and a goal. Scene and map
registrations are applied per window. Supply identity registrations when they
already share a world frame.

The C++ converter takes a native Scene and a resolved Lanelet2 map. It selects
features, transforms coordinates and normalizes tensors. The optional Python
binding calls the same converter and returns NumPy arrays.

## C++ converter

Build with a C++17 compiler, CMake, the installed T4Scene SDK, Lanelet2 Core,
Boost, Eigen3, xtensor and tl-expected. Set `CMAKE_PREFIX_PATH` to the install
prefixes of any dependencies outside the system search path. From this checkout:

```sh
cmake -S extensions/ml_planner -B build/ml_planner -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/ml_planner --parallel
cmake --install build/ml_planner
```

A colcon workspace can also build this CMake package with
`colcon build --packages-up-to t4scene_ml_planner`.
In a consumer project, call `find_package(t4scene_ml_planner CONFIG REQUIRED)`
and link `t4scene::ml_planner`.

```cpp
#include <t4scene_ml_planner/scene_input_builder.hpp>

namespace planner = t4scene::ml_planner;

// Build the context once per immutable map and reuse it for subsequent windows.
auto context = planner::build_map_context(lanelet_map);
auto result = planner::build_scene_input(scene, *context);
if (result) {
  planner::normalize_input_data(result->tensors);
}
```

`build_scene_input` returns raw features, selected track IDs and the ego-to-map
transform. On failure, `result.error()` describes the invalid input.

## Python for evaluation

Install the T4Scene C++ SDK with `-DT4SCENE_WITH_MAPS=ON`. The binding also
needs Python development headers, pybind11 2.12 or later, and the
`autoware_lanelet2_extension` shared library to register regulatory elements
when reading OSM geometry. The Humble distribution of that library links to
ROS 2 runtime libraries.

With a Python virtual environment active, install the binding into that environment:

```sh
python -m pip install '.[maps]' 'pybind11>=2.12'
cmake -S extensions/ml_planner -B build/ml_planner_python \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" \
  -DT4SCENE_ML_PLANNER_WITH_PYTHON=ON \
  -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/ml_planner_python --parallel
cmake --install build/ml_planner_python
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The dynamic loader must also be able to find the SDK and Lanelet2 libraries.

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
the decision anchor by default. Select `TrafficLightFuture::Recorded` in C++ or
`TrafficLightFuture.RECORDED` in Python to use 80 recorded future rows for traffic
lights. Other inputs do not read those future rows.

The adapter uses the signal batch timestamp for every element in the batch.
Element timestamps, when present, must match that batch timestamp. The ROS 2
generator supplies this shared timestamp for each message.
