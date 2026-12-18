"""Worst-case rate of a fixed cohort, read from the question text: some units are still unresolved and each may turn out bad.

A request can give the cohort size, how many units are adjudicated, how many of those were bad, and a rate limit that the worst case must meet.
The numbers are in the question, not in the reports, so the report-based secondary metric stays pending while the question's own rule decides.
"""
from __future__ import annotations

import math
import re

COHORT = re.compile(r"fixed (\d+)[- ]\w+ cohort|cohort of (\d+)", re.I)
ADJUDICATED = re.compile(r"(\d+) (?:have been|are|were) (?:adjudicated|resolved|settled|confirmed)", re.I)
HANDOFF = re.compile(r"records (\d+) \w+ among the (\d+) adjudicated", re.I)
RATE_LIMIT = re.compile(r"worst-case rate to be at or below the (\d+(?:\.\d+)?)% limit", re.I)
LANGUAGES = {"spanish": "es", "english": "en", "french": "fr", "german": "de", "portuguese": "pt", "italian": "it", "hindi": "hi", "japanese": "ja"}


def worst_case(q: str) -> dict | None:
    """None when the question has no such rule."""
    co, adj, hand, lim = COHORT.search(q), ADJUDICATED.search(q), HANDOFF.search(q), RATE_LIMIT.search(q)
    if not (co and adj and hand and lim):
        return None
    cohort = int(co.group(1) or co.group(2))
    unresolved, bad, limit = cohort - int(adj.group(1)), int(hand.group(1)), float(lim.group(1))
    worst = (bad + unresolved) / cohort * 100
    return {"cohort": cohort, "unresolved": unresolved, "bad_so_far": bad, "limit_pct": limit, "best_case_rate_pct": round(bad / cohort * 100, 2),
            "worst_case_rate_pct": round(worst, 2), "meets_limit": worst <= limit + 1e-9, "tolerable_additional": max(0, math.floor(limit * cohort / 100 + 1e-9) - bad)}


def qualifying_rule(q: str, language: str | None, secondary_status: str) -> str | None:
    """The rule text when this unsettled option, in the language the question names, meets the worst-case limit."""
    wc = worst_case(q)
    codes = {c for name, c in LANGUAGES.items() if name in q.lower()}
    if wc is None or not wc["meets_limit"] or secondary_status != "pending" or (language or "")[:2] not in codes:
        return None
    return f"worst-case rate {wc['worst_case_rate_pct']}% is within the {wc['limit_pct']:g}% limit"
