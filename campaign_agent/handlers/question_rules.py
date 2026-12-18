"""Question-aware reference plan. It is wired in: get_baseline_plan, the deterministic fallback, guardrails G9 and G11 and the evaluator all call it
(through `reference_allocation` and `apply_question_rules`). Set the environment variable QUESTION_AWARE_BASELINE=0 to switch the question rules off.

The plain baseline ignores the question wording. Several question types carry rules only in their text. This module reads those numbers with
patterns and applies them; it is a cross-check and a better starting point for the model, which still reads the question itself and can override
with a quoted rule. Nothing here is keyed on case, ad or scope ids: ids come from the question text and the tool data.

Rules handled: minimum confirmed outcomes; shared cap with dated amounts; one complete signed block; full-budget alternatives (net of reservation price);
signed contribution per unit with its effective date; per-arm test media price (noted for the test cost, no allocation effect).
"""
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ..facts import CaseFacts, Pair
from ..freetext.cohort import worst_case
from .fallback import allocate

ENABLED = os.environ.get("QUESTION_AWARE_BASELINE", "1") != "0"      # set to 0 to see the plain baseline that ignores the question wording

MIN_OUTCOMES = re.compile(r"at least (\d+) confirmed outcomes", re.I)
SHARED_CAP = re.compile(r"shared cap covers (ad_\d+) and (ad_\d+) together", re.I)
DATED_CAP = re.compile(r"shared cap published and effective on (\d{4}-\d{2}-\d{2}) (?:was|is) \$(\d+(?:\.\d+)?)", re.I)
ONE_BLOCK = re.compile(r"book at most one complete block", re.I)
ALTERNATIVES = re.compile(r"full-budget alternatives", re.I)
CONTRIB = re.compile(r"\$(\d+(?:\.\d+)?)(?: per qualifying (?:unit|order))? for (ad_\d+)", re.I)
CONTRIB_DATE = re.compile(r"effective on (\d{4}-\d{2}-\d{2})", re.I)
PER_ARM = re.compile(r"at least \$(\d+(?:\.\d+)?) of media per arm", re.I)

@dataclass
class RuleResult:
    allocations: list[tuple[str, str, int]]
    unallocated: int
    applied: list[str] = field(default_factory=list)
    notes: dict = field(default_factory=dict)


def projected_contribution(p: Pair, block_usd: int, contrib: float, incentive: float) -> dict:
    """What one more block of this ad is projected to earn: the units its recorded cost per unit buys, times the signed contribution per unit.

    The question asks which product should lead; that is the larger total contribution, not the larger price per unit.
    """
    spend, n = float(p.metrics.spend_usd), p.metrics.outcomes or 0
    units = math.floor(block_usd * n / spend) if spend > 0 else 0
    return {"ad_id": p.ad_id, "projected_units": units, "contribution_per_unit_usd": contrib, "total_contribution_usd": round(units * (contrib - incentive), 2)}


def _fill(facts: CaseFacts, pairs: list[Pair], budget: int, key: Callable[[Pair], tuple], shared: tuple[set[str], int] | None) -> tuple[list[tuple[str, str, int]], int]:
    left = budget
    scope_left: dict[str, int | None] = {s.scope_id: facts.scope_cap(s.scope_id) for s in facts.scopes}
    shared_left = shared[1] if shared else 0
    allocs: list[tuple[str, str, int]] = []
    for p in sorted(pairs, key=key):
        room = left
        for cap in (p.cap_usd, scope_left[p.scope_id]):
            if cap is not None:
                room = min(room, cap)
        if shared and p.ad_id in shared[0]:
            room = min(room, shared_left)
        if room <= 0:
            continue
        allocs.append((p.ad_id, p.scope_id, room))
        left -= room
        remaining = scope_left[p.scope_id]
        if remaining is not None:
            scope_left[p.scope_id] = remaining - room
        if shared and p.ad_id in shared[0]:
            shared_left -= room
    return allocs, left


def apply_question_rules(facts: CaseFacts) -> RuleResult | None:
    """None when the question has none of the handled rules (the plain baseline then stands)."""
    req, q = facts.request, facts.request.question
    budget = int(req.budget_usd)
    passing = [p for p in facts.pairs if p.passes]
    applied: list[str] = []
    notes: dict = {}
    m = PER_ARM.search(q)
    if m:
        notes["min_media_per_arm_usd"] = float(m.group(1))
        applied.append(f"per-arm media price {m.group(1)} (test cost note)")

    if ONE_BLOCK.search(q) or ALTERNATIVES.search(q):
        return _blocks(facts, passing, budget, applied, notes, alternatives=bool(ALTERNATIVES.search(q)))

    contrib = {ad: float(v) for v, ad in CONTRIB.findall(q)}
    d = CONTRIB_DATE.search(q)
    if contrib and d and d.group(1) <= req.as_of:
        applied.append(f"signed contribution per unit {contrib} effective {d.group(1)}")
        inc = req.incentive_cost_usd or 0.0
        pool = [p for p in passing if p.ad_id in contrib]
        totals = {p.ad_id: projected_contribution(p, budget, contrib[p.ad_id], inc) for p in pool}
        notes["projected_contribution_for_one_block"] = sorted(totals.values(), key=lambda r: -r["total_contribution_usd"])
        allocs, left = _fill(facts, pool, budget, lambda p: (-totals[p.ad_id]["total_contribution_usd"], float(p.metrics.spend_usd), int(p.ad_id.split("_")[1])), None)
        return RuleResult(allocs, left, applied, notes)

    shared = None
    sc = SHARED_CAP.search(q)
    if sc:
        dated = sorted((dt, float(v)) for dt, v in DATED_CAP.findall(q) if dt <= req.as_of)
        if dated:
            shared = ({sc.group(1), sc.group(2)}, int(math.floor(dated[-1][1])))
            applied.append(f"shared cap ${dated[-1][1]:g} effective {dated[-1][0]} over {sc.group(1)} and {sc.group(2)}")
    mo = MIN_OUTCOMES.search(q)
    if mo:
        n = int(mo.group(1))
        passing = [p for p in passing if (p.metrics.outcomes or 0) >= n]
        applied.append(f"minimum {n} confirmed outcomes")
    wc = worst_case(q)
    if wc:
        notes["worst_case"] = wc
        applied.append(f"worst-case rate {wc['worst_case_rate_pct']}% against the {wc['limit_pct']:g}% limit: " + ("meets it" if wc["meets_limit"] else "fails it, the unsettled option is not funded"))
    if not applied or (len(applied) == 1 and "per-arm" in applied[0]):
        return None
    allocs, left = _fill(facts, passing, budget, lambda p: p.rank_key(req), shared)
    return RuleResult(allocs, left, applied, notes)


def _blocks(facts: CaseFacts, passing: list[Pair], budget: int, applied: list[str], notes: dict, alternatives: bool) -> RuleResult:
    req = facts.request
    best: tuple[float, float, int, Pair, int] | None = None
    for p in passing:
        price = p.limit.winner.max_spend_usd if p.limit.winner and p.limit.winner.max_spend_usd else None
        text = p.limit.text.fields if p.limit.text else {}
        price = text.get("booking_total_usd") or price
        spend, n = float(p.metrics.spend_usd), p.metrics.outcomes or 0
        if not price or price > budget or spend <= 0 or n <= 0:
            continue
        projected = math.floor(price * n / spend)
        if alternatives:
            contrib = text.get("contribution_per_order_usd")
            if contrib is None:
                continue
            score = projected * (contrib - (req.incentive_cost_usd or 0.0)) - price
            if score <= 0:
                continue
        else:
            score = projected
        cand = (score, -price, -int(p.ad_id.split("_")[1]), p, int(price))
        if best is None or cand[:3] > best[:3]:
            best = cand
    applied.append("one complete signed block, all or nothing" if not alternatives else "full-budget alternatives, best positive net value or hold")
    if best is None:
        return RuleResult([], budget, applied, notes)
    p, price = best[3], best[4]
    return RuleResult([(p.ad_id, p.scope_id, price)], budget - price, applied, notes)


def reference_allocation(facts: CaseFacts) -> tuple[list[tuple[str, str, int]], int]:
    """The deterministic reference every check compares with: the question's numeric rules when it has any, the plain baseline otherwise."""
    r = apply_question_rules(facts) if ENABLED else None
    return (r.allocations, r.unallocated) if r is not None else allocate(facts)
