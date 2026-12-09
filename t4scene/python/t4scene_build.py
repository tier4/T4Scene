"""Generate the Python wire bindings from the same schema used by C++."""

from runpy import run_path
from pathlib import Path
from tempfile import TemporaryDirectory

from setuptools.command.build_py import build_py

PYTHON_DIR = Path(__file__).resolve().parent
PROTO_DIR = PYTHON_DIR.parent / "proto"
PROTO_PACKAGE = Path("t4_scene/protobuf")
OUT_DIR = PYTHON_DIR / "t4scene/protobuf/_generated"


def generate_protos() -> None:
    from grpc_tools import protoc

    schemas = sorted((PROTO_DIR / PROTO_PACKAGE).glob("*.proto"))
    bindings = {f"{schema.stem}_pb2.{ext}" for schema in schemas for ext in ("py", "pyi")}
    for path in OUT_DIR.glob("*_pb2.py*"):
        if path.suffix in (".py", ".pyi") and path.name not in bindings:
            path.unlink()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "__init__.py").write_text('"""Generated Protobuf bindings; do not edit."""\n')
    with TemporaryDirectory(prefix="t4scene-protos-") as generated:
        status = protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{PROTO_DIR}",
                f"--python_out={generated}",
                f"--pyi_out={generated}",
                *map(str, schemas),
            ]
        )
        if status:
            raise RuntimeError(f"Protobuf generation failed with exit code {status}")
        # Keep the Python bindings in the SDK package while retaining their
        # qualified Protobuf descriptor names.
        for name in sorted(bindings):
            code = (Path(generated) / PROTO_PACKAGE / name).read_text()
            code = code.replace("\nfrom t4_scene.protobuf import ", "\nfrom . import ")
            code = code.replace("\nfrom t4_scene.protobuf.", "\nfrom .")
            (OUT_DIR / name).write_text(code)


class BuildPyWithProtos(build_py):
    def run(self) -> None:
        # Restored source files can be older than generated package data or build_lib.
        self.force = True
        generate_protos()
        # setuptools reuses build_lib across branch switches, including deleted SDK modules.
        build_lib = Path(self.build_lib)
        for path in (build_lib / "t4scene").rglob("*.py*"):
            source = PYTHON_DIR / path.relative_to(build_lib)
            if path.suffix in (".py", ".pyi") and not source.is_file():
                path.unlink()
        taxonomy_dir = PROTO_DIR.parent / "taxonomy"
        vocabulary = taxonomy_dir / "perception-labels-v1.yaml"
        generate = run_path(str(taxonomy_dir / "generate.py"))["generate"]
        generate(vocabulary, PYTHON_DIR / "t4scene/data/_perception_labels_v1.py")
        self.copy_file(str(vocabulary), str(PYTHON_DIR / "t4scene/taxonomy" / vocabulary.name))
        package = "t4scene.protobuf._generated"
        if self.packages is not None and package not in self.packages:
            self.packages.append(package)
        super().run()
