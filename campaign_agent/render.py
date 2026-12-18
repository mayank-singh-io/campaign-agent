"""Turns a Plan (what to fund, what to cite, what to say) plus the computed facts into one output.csv row.

Python writes every number: spend, outcomes, metric values and statuses, evidence details. A plan only names ids and whole-dollar amounts.
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from .data.store import Store
from .facts import CaseFacts, Pair, money

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json", "creative_recommendations_json",
          "comparisons_json", "evidence_refs_json", "rationale"]


@dataclass
class Plan:
    allocations: list[tuple[str, str, int]] = field(default_factory=list)     # (ad_id, scope_id, whole dollars)
    unallocated_usd: int = 0
    metric_pairs: list[tuple[str, str]] | None = None                         # None = every eligible pair of the case
    creative: list[dict] = field(default_factory=list)
    comparisons: list[dict] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)                     # extra ids to cite after the automatic ones
    rationale: str = ""
    template: str = "other"


def jdump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def num(x: Any) -> Any:
    """Decimal or int to a JSON number: whole values of counts stay ints, money keeps its decimals."""
    if x is None:
        return None
    if isinstance(x, Decimal):
        return float(x)
    return x


def plain_number(x: float | int) -> float | int:
    x = float(x)
    return int(x) if x == int(x) else x


def nice_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return d.strftime("%b ") + str(d.day)


def label(sc: Any) -> str:
    return sc.region or sc.country


def metric_name(name: str) -> str:
    return name.replace("_", " ")


def objective_phrase(req: Any) -> str:
    return {"cost_per_outcome": "Lower cost per qualifying outcome", "max_confirmed_outcomes": "More confirmed qualifying outcomes",
            "net_value": "Higher net value"}.get(req.objective, req.objective)


def evidence_registry(store: Store, facts: CaseFacts) -> dict[str, str]:
    """Every citable id of the case, visible at as_of, with the plain sentence that says what it supports (insertion order = reading order)."""
    req = facts.request
    reg: dict[str, str] = {req.case_id: f"{objective_phrase(req)}. The budget is {money(req.budget_usd)} and the evidence cutoff is {nice_date(req.as_of)}."}
    for sc in facts.scopes:
        if sc.eligible:
            cap = f"Spend cap {money(sc.max_spend_usd)}." if sc.max_spend_usd is not None else "No scope spend cap listed."
            reg[sc.scope_id] = f"Eligible placement in {label(sc)}. {cap}"
        else:
            reg[sc.scope_id] = f"Not an eligible placement in {label(sc)}."
    for p in facts.pairs:
        m = p.metrics
        where = label(p.scope)
        for rid in m.outcome_report_ids:
            if m.outcomes is not None:
                reg[rid] = f"{where} qualifying outcome report for {p.ad_id}: {m.outcomes} outcomes on {money(m.spend_usd)} spend."
            else:
                when = f" Expected {nice_date(m.pending_until[0])}." if m.pending_until else ""
                reg[rid] = f"{where} qualifying outcome report for {p.ad_id} is pending.{when}"
        for rid in m.secondary_report_ids:
            s = m.secondary
            if s.status == "confirmed" and s.numerator is not None:
                reg[rid] = f"{metric_name(s.name).capitalize()} was {s.numerator} of {s.denominator} over {s.window_days} days."
            else:
                when = f" Expected {nice_date(m.pending_until[0])}." if m.pending_until else ""
                reg[rid] = f"{metric_name(s.name).capitalize()} for {p.ad_id} in {where} is pending.{when}"
        if p.limit.winner is not None:
            w = p.limit.winner
            cap = f"Spend cap {money(w.max_spend_usd)}." if w.max_spend_usd is not None else "No dollar cap."
            reg[w.limit_id] = f"Ad limit for {p.ad_id} in {where}. {cap}"
        for l in store.visible_limits(p.scope_id, p.ad_id, req.as_of):
            reg.setdefault(l.limit_id, f"Limit note for {p.ad_id} in {where}, effective {l.effective_on}.")
        ad = store.ads.get(p.ad_id)
        reg.setdefault(p.ad_id, f"Creative {p.ad_id}: {(ad.ad_copy or '')[:120]}" if ad else f"Creative {p.ad_id}.")
        for dl in m.delivery_ids:
            reg.setdefault(dl, f"Delivery of {p.ad_id} in {where}: {money(store.deliveries[dl].spend_usd)} spend.")
            for arm in store.visible_arms(dl, req.as_of):
                reg.setdefault(arm.comparison_id, f"Completed comparison; arm {arm.arm_id} is the delivery of {p.ad_id} in {where}.")
            for g in store.visible_segments(dl, req.as_of):
                reg.setdefault(g.segment_report_id, f"Video segment {g.segment_start_ms}-{g.segment_end_ms} ms for {p.ad_id}.")
    return reg


def default_citations(facts: CaseFacts, plan: Plan, reg: dict[str, str]) -> list[str]:
    """Case, then scopes, then per-pair report pairs (outcome then secondary), then limits. Pairs that matter first."""
    req = facts.request
    funded = {(a, s) for a, s, _ in plan.allocations}
    shown = shown_pairs(facts, plan)
    order: list[str] = [req.case_id]
    seen_scopes = []
    for ad, sid in shown:
        if sid not in seen_scopes:
            seen_scopes.append(sid)
    order += seen_scopes
    for ad, sid in shown:
        p = facts.pair(ad, sid)
        if p:
            order += list(p.metrics.outcome_report_ids)
            order += list(p.metrics.secondary_report_ids)
    for ad, sid in shown:
        p = facts.pair(ad, sid)
        if p and p.limit.winner is not None and (ad, sid) in funded:
            order.append(p.limit.winner.limit_id)
    order += plan.evidence_ids
    out: list[str] = []
    for i in order:
        if i in reg and i not in out:
            out.append(i)
    return out


def metric_object(p: Pair) -> dict:
    m = p.metrics
    pr, s = m.primary, m.secondary
    obj: dict[str, Any] = {"ad_variant_id": p.ad_id, "scope": {"scope_id": p.scope_id}}
    if m.spend_usd is not None:
        obj["spend_usd"] = float(m.spend_usd)
    obj["qualifying_outcomes"] = m.outcomes
    obj["primary"] = {"name": pr.name, "unit": pr.unit, "value": num(pr.value), "status": pr.status}
    sec = {"name": s.name, "unit": "percent", "value": num(s.value)}
    if s.status == "confirmed" and s.numerator is not None:          # the counts behind the rate, so a reviewer can check it
        sec["numerator"], sec["denominator"] = s.numerator, s.denominator
    sec.update({"status": s.status, "limit": float(s.limit) if s.limit is not None else None, "operator": s.operator,
                "meets_limit": s.meets_limit})
    obj["secondary"] = sec
    return obj


def shown_pairs(facts: CaseFacts, plan: Plan) -> list[tuple[str, str]]:
    """Every pair in an eligible scope (the samples show unfunded ones too, with the reason) plus any pair the plan names."""
    keys = [(p.ad_id, p.scope_id) for p in facts.pairs if p.scope.eligible]
    keys += [k for k in (plan.metric_pairs or []) if facts.pair(*k) and k not in keys]
    return keys


def render_row(store: Store, facts: CaseFacts, plan: Plan) -> dict[str, str]:
    req = facts.request
    reg = evidence_registry(store, facts)
    shown = shown_pairs(facts, plan)
    metrics = [metric_object(p) for a, s in shown if (p := facts.pair(a, s)) is not None]
    allocs = [{"ad_variant_id": a, "scope": {"scope_id": s}, "allocation_usd": int(u)} for a, s, u in plan.allocations if u > 0]
    refs = [{"source_id": i, "detail": reg[i]} for i in default_citations(facts, plan, reg)]
    return {"case_id": req.case_id, "allocations_json": jdump(allocs), "unallocated_budget_usd": str(plain_number(plan.unallocated_usd)),
            "decision_metrics_json": jdump(metrics), "creative_recommendations_json": jdump(plan.creative),
            "comparisons_json": jdump(plan.comparisons), "evidence_refs_json": jdump(refs), "rationale": plan.rationale}


def write_csv(path: Any, rows: list[dict[str, str]]) -> None:
    """UTF-8, LF line endings (SUBMISSION.md), written explicitly so Windows does not turn them into CRLF."""
    buf = io.StringIO(newline="")
    w = csv.DictWriter(buf, fieldnames=HEADER, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
