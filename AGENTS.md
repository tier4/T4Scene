# T4Scene development guidelines

## Place changes with their users

Keep the shared Protobuf schema, editable Python and C++ records, data constraints
and explicit Protobuf IO in `t4scene/`. Before adding a public helper, identify the
producer or consumer operation that needs it and check the existing public API.

ROS2 topic and rosbag readers belong in the ROS2 integration. Share message
conversion and Scene assembly there when both input paths need them. Keep topic
names, message selection, interpolation and map acquisition with the producer.
Keep model features, inference and the meanings of `model_data` keys with the
consumer. Integrations depend on the standalone SDK, which must work without
ROS2, Autoware, Torch or Lanelet2.

Put optional model adapters shared by independent consumers in `extensions/`.
Each extension owns its model-specific features, packages and tests. Keep the
extension's dependencies out of the core SDK.

## Validate at the boundary that owns the requirement

Core checks data structure, time ordering and consistency across fields. Keep
window size, topic selection and resampling limits in the generator that builds
the Scene. Preserve missing observations and their masks. Each adapter or
evaluator decides which fields and how much valid history or future it requires.

## Preserve computation and exchange semantics

Keep one Python namespace and one installed CMake package, both named `t4scene`.
Use native editable records in both languages and convert explicitly at the
Protobuf boundary. Match field meanings, units, coordinates and missing values
across languages.

Use the shared Python `Array` type for numeric-array fields. Preserve NumPy
masks and Torch device and gradient information during computation. Make backend
conversion explicit. In C++, retain ownership when sharing arrays or slices
and clone shared storage before writing. Keep xtensor and inference engines
optional. Scenes may share a read-only native Lanelet2 map. On the wire, a Scene
carries map registration and a reference to separately transferable geometry.

## Keep documentation with each component

Give each component a `README.md` in its own directory. Explain what a caller
uses it for, how to enter through its public API, and any assumptions the caller
must supply. Update that README alongside changes to the interface. For example,
the wire-format description belongs in `t4scene/proto/README.md`.

Use the root README for the project overview, installation and links to the
component READMEs. Link across components for shared concepts. Each component
owns its guide in its directory, without a parallel `docs/` manual. Write
source, comments and documentation in English. Keep upstream attribution and
schema identity in `LICENSE`.

## Verify through installed public interfaces

Keep runnable usage examples in the component tests under `t4scene/python/tests/`
and `t4scene/cpp/tests/`. Use `t4scene/tests/` for Python/C++ exchange and parity tests.
Link to a relevant test when a reader needs a complete example. CI builds and
installs the SDK before running the Python suite and independent CMake/CTest
consumers.

For changes to shared fields or codecs, exercise Python/C++ exchange. For
changes to array or map handling, check the affected sharing, mutation and
optional-dependency paths. Keep generated bindings, build outputs and local
datasets out of version control.
