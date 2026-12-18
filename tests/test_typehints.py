"""Rubric: type hints on functions. Every function in the shipped code has annotated parameters and a return type."""
import sys

from campaign_agent.config import CODE_DIR

sys.path.insert(0, str(CODE_DIR / "scripts"))
from check_typehints import ROOT, missing  # noqa: E402


def test_every_function_is_annotated():
    files = list((ROOT / "campaign_agent").rglob("*.py")) + [ROOT / "main.py"] + list((ROOT / "evaluation").glob("*.py"))
    bad = [m for f in files for m in missing(f)]
    assert bad == [], "\n".join(bad)
