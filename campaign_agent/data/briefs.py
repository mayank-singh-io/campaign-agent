"""Parse dataset/campaign_briefs/*.md. Every brief has the same fixed shape (checked by the tests)."""
from __future__ import annotations

import re
from pathlib import Path

from .models import Brief


def _field(text: str, name: str) -> str:
    m = re.search(r"^- \*\*" + re.escape(name) + r"\*\*\s*(.+)$", text, re.M)
    if not m:
        raise ValueError(f"brief is missing field {name!r}")
    return m.group(1).strip()


def _section(text: str, heading: str) -> str:
    m = re.search(r"^## " + re.escape(heading) + r"\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise ValueError(f"brief is missing section {heading!r}")
    return m.group(1).strip()


def _usd(s: str) -> float:
    m = re.search(r"USD\s*([\d,]+(?:\.\d+)?)", s)
    if not m:
        raise ValueError(f"no USD amount in {s!r}")
    return float(m.group(1).replace(",", ""))


def _first(pattern: str, text: str, what: str) -> str:
    m = re.search(pattern, text, re.M)
    if not m:
        raise ValueError(f"brief is missing its {what}")
    return m.group(1)


def parse_brief(path: Path) -> Brief:
    text = path.read_text(encoding="utf-8")
    title = _first(r"^# (.+)$", text, "title").strip()
    return Brief(
        campaign_id=_first(r"^- \*\*Campaign ID\*\*\s*`(campaign_\d+)`", text, "campaign id"),
        brand=path.stem,
        title=title,
        about=_section(text, "What the campaign is about"),
        primary_metric=_field(text, "Primary metric"),
        qualifying_outcome=_field(text, "Qualifying outcome"),
        total_budget_usd=_usd(_field(text, "Total budget")),
        testing_allowance_usd=_usd(_field(text, "Testing allowance")),
        decision_deadline=_field(text, "Decision deadline"),
    )


def load_briefs(folder: Path) -> dict[str, Brief]:
    briefs = [parse_brief(p) for p in sorted(folder.glob("*.md"))]
    by_id = {b.campaign_id: b for b in briefs}
    if len(by_id) != len(briefs):
        raise ValueError("two briefs share a campaign id")
    return by_id
