"""Rules-first classifier for `outcome_reports.measurement_definition` (NULL means a plain, ordinary report).

classes
  FINAL         a reconciled / signed final count: usable as the decision value
  DEFINITION    just says what the event counts (including peer campaigns' own outcome wording): usable, informational
  PENDING       the review is still open: the value is not final (status pending)
  PLACEHOLDER   a dashboard or planning-deck number, a provisional or unreconciled export: do not use as the outcome
  PARTIAL       covers only part of the window (partial day, partial export): status partial_window at best
  METRIC_DEF    describes a click / session / start / interaction count rather than the success event
"""
from __future__ import annotations

import re
from dataclasses import dataclass

USABLE_AS_OUTCOME = {"FINAL", "DEFINITION", "METRIC_DEF"}

RULES: list[tuple[str, re.Pattern]] = [(c, re.compile(p, re.I)) for c, p in [
    ("PENDING", r"\bstill open\b|\breconciliation pending\b|\breview (is )?(still )?(open|pending)\b|\bawaiting (review|reconciliation)\b"),
    ("PLACEHOLDER", r"placeholder|planning (deck|attribution)|^provisional\b|dashboard export|\bincludes? repeated\b|\bunreconciled\b"),
    ("PARTIAL", r"\bpartial\b|\bincomplete\b|\bfirst (\w+ )?hours?\b|^(numerator|denominator) (for|of) the (old|legacy|previous)\b"),
    ("FINAL", r"^final\b|^signed\b|^reconciled\b|\bdeduplicated\b"),
    ("METRIC_DEF", r"^(?:[\w-]+ ){0,3}(clicks?|starts?|interactions?|sessions?|attempts?)\b|^session denominator"),
    ("DEFINITION", r"^(an? |one |the first |first )|outcome\.|^attributed\b|^counts "),
]]


@dataclass(frozen=True)
class DefinitionText:
    cls: str

    @property
    def usable(self) -> bool:
        return self.cls in USABLE_AS_OUTCOME


def classify_definition(text: str | None) -> DefinitionText:
    if text is None or not text.strip():
        return DefinitionText("DEFINITION")  # no text at all: an ordinary report, usable
    return DefinitionText(next((c for c, rx in RULES if rx.search(text.strip())), "UNKNOWN"))
