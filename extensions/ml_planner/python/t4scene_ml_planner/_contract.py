"""Names and order of the model features shared by the Python interfaces."""

import json
from importlib.resources import files

INPUT_NAMES = tuple(
    json.loads(files(__package__).joinpath("contract.json").read_text(encoding="utf-8"))[
        "input_shapes"
    ]
)
