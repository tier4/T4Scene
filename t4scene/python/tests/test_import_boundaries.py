"""Installed core definitions and wire codecs do not load optional runtimes."""

import subprocess
import sys


def test_installed_core_and_codecs_import_without_optional_integrations(tmp_path):
    program = r"""
import importlib
import importlib.abc
import pkgutil
import sys

forbidden = (
    "torch", "lanelet2", "shapely", "scipy", "rclpy",
    "rosbag2_py", "sensor_msgs", "geometry_msgs", "nav_msgs",
)

class NoOptionalRuntimes(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in forbidden:
            raise AssertionError(f"core import attempted optional runtime {fullname}")

sys.meta_path.insert(0, NoOptionalRuntimes())
import numpy as np
import t4scene
import t4scene.data
import t4scene.protobuf
from t4scene.requirements import SceneRequirements

for module in pkgutil.iter_modules(t4scene.data.__path__, "t4scene.data."):
    importlib.import_module(module.name)
for name in ("arrays", "blocks", "fixed", "maps", "model_data", "plans", "routes", "scene", "tag_sets"):
    importlib.import_module(f"t4scene.protobuf.{name}")

assert not {"sources", "maps", "_vendor", "common"}.intersection(
    module.name for module in pkgutil.iter_modules(t4scene.__path__)
)

scene = t4scene.T4Scene(t4scene.SceneMetadata("no-optional-runtime"), np.array([1]), 0)
SceneRequirements().validate(scene)
wire = t4scene.protobuf.to_proto(scene)
restored = t4scene.protobuf.from_proto(wire)
assert restored.scene_metadata.scene_id == "no-optional-runtime"
assert not any(name.split(".")[0] in forbidden for name in sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", program], cwd=tmp_path, check=True)
