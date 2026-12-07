"""Generate the SDK names for the bundled v1 perception vocabulary."""

import argparse
from pathlib import Path

import yaml


def generate(source, output):
    taxonomy = yaml.safe_load(source.read_text())
    labels = taxonomy["labels"]
    reference = taxonomy["version"]
    members = [(entry["name"].upper(), index) for index, entry in labels.items()]
    if output.suffix == ".py":
        lines = [
            '"""Generated from perception-labels-v1.yaml."""',
            "from enum import IntEnum",
            "",
            f'DEFAULT_LABEL_TAXONOMY = "{reference}"',
            "",
            "class PerceptionLabelV1(IntEnum):",
            *(f"    {name} = {index}" for name, index in members),
        ]
    else:
        lines = [
            "// Generated from perception-labels-v1.yaml.",
            "#pragma once",
            "#include <cstdint>",
            "namespace t4scene {",
            f'inline constexpr char default_label_taxonomy[] = "{reference}";',
            "enum class PerceptionLabelV1 : std::int64_t {",
            *(f"  {name} = {index}," for name, index in members),
            "};",
            f"inline constexpr unsigned perception_label_count_v1 = {len(members)};",
            "inline constexpr const char *perception_label_name_v1(std::int64_t id) {",
            "  switch (static_cast<PerceptionLabelV1>(id)) {",
            *(
                f'    case PerceptionLabelV1::{name}: return "{name.lower()}";'
                for name, _ in members
            ),
            "    default: return nullptr;",
            "  }",
            "}",
            "} // namespace t4scene",
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)
