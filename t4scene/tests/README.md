# Python and C++ exchange tests

These tests pass data between an installed Python package and a separately
compiled C++ consumer. For single-language tests, see the
[Python instructions](../python/README.md#run-the-tests) and
[C++ instructions](../cpp/README.md#run-the-tests).

## Exchange a Scene

Install the [C++ SDK](../cpp/README.md#install-the-sdk) and keep its install
prefix in `T4SCENE_PREFIX`. Run from the repository root in a Python environment.

```bash
python -m pip install ".[dev]"
cmake -S t4scene/tests -B build-exchange -DCMAKE_PREFIX_PATH="$T4SCENE_PREFIX"
cmake --build build-exchange --parallel
T4SCENE_CPP_EXCHANGE="$PWD/build-exchange/scene_exchange" \
  python -I -m pytest t4scene/tests/test_cpp_exchange.py -q
```

The [Scene tests](test_cpp_exchange.py) exchange serialized records in both
directions and compare packed time slices. They cover controller commands, planner trajectories and
perception detections, including shared source-label maps, and check that both
SDKs reject invalid batches. See the [output contract](../proto/README.md#stored-module-outputs).

## Exchange native maps

Build the SDK with `T4SCENE_WITH_MAPS=ON`, then configure and build the test
tools against that installation as above.

```bash
python -m pip install ".[maps]"
T4SCENE_MAP_EXCHANGE="$PWD/build-exchange/map_exchange" \
  python -I -m pytest t4scene/tests/test_map_exchange.py -q
```
