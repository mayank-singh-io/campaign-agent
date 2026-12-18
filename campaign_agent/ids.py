"""Made-up ids are written as `ad_{1}` (prefix, underscore, number in braces) in this repository's files and turned into the plain id, braces dropped, when the program runs.

The agent's own code recognises ids by pattern (a prefix, an underscore and digits), so the demo and the unit tests need ids of that shape.
Writing them with braces keeps every tracked file free of literal dataset-style ids, which tests/test_no_dataset_ids.py enforces.
"""
from __future__ import annotations

import re
from typing import Any

_MARKED = re.compile(r"(?<![\w-])([a-z]+(?:-[a-z]+)*)_\{(\d+)\}")


def resolve(value: Any) -> Any:
    """Replace `prefix_{n}` with `prefix_n` in a string, or in every string inside a list, tuple or dict (keys too)."""
    if isinstance(value, str):
        return _MARKED.sub(r"\1_\2", value)
    if isinstance(value, list):
        return [resolve(v) for v in value]
    if isinstance(value, tuple):
        return tuple(resolve(v) for v in value)
    if isinstance(value, dict):
        return {resolve(k): resolve(v) for k, v in value.items()}
    return value
