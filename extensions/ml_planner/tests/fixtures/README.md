# Pre-migration reference outputs

These NPZ archives hold all 16 model inputs, selected IDs in slot order, and the
ego-to-map transform from the installed Autoware Universe ML-Planner converter
at [commit b040526](https://github.com/tier4/autoware_universe/commit/b040526df9bdd77c2e3a6a35f4edc3056e8a3bc6).
The inputs are constructed entirely by `../scene_cases.py` and do not depend on
private data, ROS, or the model checkpoint. Each case is run with inferred and
recorded traffic lights, with and without normalization.

With that legacy converter and the T4Scene Python SDK available on the Python
path, run `python extensions/ml_planner/tests/capture_legacy_oracle.py` to
reproduce the arrays. The tests exercise the native binding directly and
through both its NumPy and Torch entry points, and compare all 16 model inputs
with these outputs. Do not regenerate the fixtures from the new adapter to
compensate for a mismatch.
