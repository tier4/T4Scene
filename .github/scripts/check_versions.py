"""Check that every package manifest names the same release version.

Pass a tag such as v0.1.0 to also require that the manifests match it.
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = (
    "t4scene/package.xml",
    "ros2/t4scene_generation/package.xml",
    "ros2/t4scene_ros/package.xml",
)


def main(tag=None):
    patterns = {"pyproject.toml": r'(?m)^version = "([^"]+)"$'}
    patterns.update({manifest: r"<version>([^<]+)</version>" for manifest in MANIFESTS})
    versions = {}
    for path, pattern in patterns.items():
        found = re.search(pattern, (ROOT / path).read_text())
        versions[path] = found.group(1) if found else None
    expected = tag.removeprefix("v") if tag else versions["pyproject.toml"]
    wrong = {path: version for path, version in versions.items() if version != expected}
    if wrong:
        raise SystemExit(f"expected version {expected}, found {wrong}")
    print(f"version {expected} in {len(versions)} manifests")


if __name__ == "__main__":
    main(*sys.argv[1:2])
