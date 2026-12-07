"""Generate the Python wire bindings from the same schema used by C++."""

import re
from pathlib import Path

from setuptools.command.build_py import build_py

PYTHON_DIR = Path(__file__).resolve().parent
PROTO_DIR = PYTHON_DIR.parent / "proto"
OUT_DIR = PYTHON_DIR / "t4scene/protobuf/_generated"


def generate_protos() -> None:
    from grpc_tools import protoc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "__init__.py").write_text('"""Generated Protobuf bindings; do not edit."""\n')
    status = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{PROTO_DIR}",
            f"--python_out={OUT_DIR}",
            f"--pyi_out={OUT_DIR}",
            *map(str, sorted(PROTO_DIR.glob("*.proto"))),
        ]
    )
    if status:
        raise RuntimeError(f"Protobuf generation failed with exit code {status}")
    # protoc imports a schema by its bare import path; make it a package-relative import.
    for path in OUT_DIR.glob("*_pb2.py*"):
        path.write_text(
            re.sub(r"^import (\w+_pb2)\b", r"from . import \1", path.read_text(), flags=re.M)
        )


class BuildPyWithProtos(build_py):
    def run(self) -> None:
        generate_protos()
        package = "t4scene.protobuf._generated"
        if self.packages is not None and package not in self.packages:
            self.packages.append(package)
        super().run()
