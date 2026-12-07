"""The source reference's JSON Schema, pinned beside the module (`python -m recant.memory.schema` rewrites it)."""
from __future__ import annotations

import json
from pathlib import Path

from .model import SourceRef

SOURCE_REF_FORMAT_VERSION = 1
PATH = Path(__file__).with_name("source-ref.schema.json")


def build() -> dict:
    return {"x-format": "source-ref", "x-format-version": SOURCE_REF_FORMAT_VERSION, **SourceRef.model_json_schema()}


def render() -> str:
    return json.dumps(build(), indent=2, sort_keys=True) + "\n"


if __name__ == "__main__":
    PATH.write_text(render())
    print(PATH.name)
