"""Case facts: every (ad, scope) pair of a case with its metrics and its effective spend cap. Pure Python over the data layer.

This is what the tools return and what the guardrails check against, so a plan can never rest on a number the model made up.
Effective cap of a pair = min(scope cap, winning ad-level limit, capacity-implied spend), floored to whole dollars.
A scope with no cap anywhere is "uncapped": the request budget is its only bound (an assumption, see docs/conventions.md).
The scope cap is shared by every ad placed in that scope.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal

from .data.models import Request, Scope
from .data.store import Store
from .evidence import LimitResolution, resolve_limit
from .freetext.cohort import qualifying_rule
from .metrics import AdScopeMetrics, ad_scope_metrics

CONFIRMED = "confirmed"


@dataclass(frozen=True)
class Pair:
    case_id: str
    ad_id: str
    scope: Scope
    metrics: AdScopeMetrics
    limit: LimitResolution
    cap_usd: int | None          # None = no cap anywhere (uncapped)
    cap_note: str
    question_rule: str | None = None      # the question's own worst-case rule qualifies this unsettled option

    @property
    def scope_id(self) -> str:
        return self.scope.scope_id

    @property
    def passes(self) -> bool:
        """Fundable: eligible scope, confirmed success-event report, confirmed secondary report that meets the limit."""
        m = self.metrics
        sec_ok = (m.secondary.status == CONFIRMED and m.secondary.meets_limit is True) or self.question_rule is not None
        return bool(self.scope.eligible and m.primary.status == CONFIRMED and m.primary.value is not None and sec_ok)

    @property
    def blocker(self) -> str | None:
        m = self.metrics
        if not self.scope.eligible:
            return "scope not eligible"
        if m.primary.status != CONFIRMED or m.primary.value is None:
            return f"success event {m.primary.status}"
        if m.secondary.status != CONFIRMED and self.question_rule is None:
            return f"secondary metric {m.secondary.status}"
        if m.secondary.meets_limit is not True and self.question_rule is None:
            return "secondary metric misses the limit"
        return None

    def rank_key(self, req: Request) -> tuple[float, float, int]:
        """Lower is better. Objective first, then lower spend, then ad id (the tie rules of the samples)."""
        m = self.metrics
        spend = float(m.spend_usd)
        n = m.outcomes or 0
        if req.objective == "cost_per_outcome":
            primary = spend / n if n else math.inf
        elif req.objective == "max_confirmed_outcomes":
            primary = spend / n if n else math.inf           # most outcomes per dollar of the capped budget
        else:                                                  # net_value: net value per dollar spent
            net = n * (req.outcome_value_usd or 0) - spend - n * (req.incentive_cost_usd or 0)
            primary = -(net / spend) if spend else math.inf
        return (primary, spend, int(self.ad_id.split("_")[1]))


@dataclass
class CaseFacts:
    request: Request
    scopes: list[Scope]
    pairs: list[Pair] = field(default_factory=list)

    def pair(self, ad_id: str, scope_id: str) -> Pair | None:
        return next((p for p in self.pairs if p.ad_id == ad_id and p.scope_id == scope_id), None)

    def scope_cap(self, scope_id: str) -> int | None:
        sc = next((s for s in self.scopes if s.scope_id == scope_id), None)
        return None if sc is None or sc.max_spend_usd is None else int(math.floor(sc.max_spend_usd))


def _cap(scope: Scope, lim: LimitResolution, m: AdScopeMetrics) -> tuple[int | None, str]:
    caps: list[tuple[float, str]] = []
    if scope.max_spend_usd is not None:
        caps.append((scope.max_spend_usd, f"scope cap ${scope.max_spend_usd:g}"))
    if lim.winner is not None and lim.max_spend_usd is not None:
        caps.append((lim.max_spend_usd, f"ad limit ${lim.max_spend_usd:g} ({lim.winner.limit_id})"))
    if lim.winner is not None and lim.remaining_capacity is not None and m.outcomes and m.spend_usd > 0:
        unit = float(m.spend_usd) / m.outcomes
        implied = lim.remaining_capacity * unit
        caps.append((implied, f"remaining capacity {lim.remaining_capacity} units (about ${implied:.2f})"))
    if not caps:
        return None, "uncapped scope (budget is the only bound)"
    value, note = min(caps, key=lambda c: c[0])
    return int(math.floor(value + 1e-9)), note


def case_facts(store: Store, case_id: str) -> CaseFacts:
    req = store.requests[case_id]
    scopes = sorted(store.scopes_for(case_id), key=lambda s: int(s.scope_id.split("_")[1]))
    facts = CaseFacts(req, scopes)
    for sc in scopes:
        ads = sorted({d.ad_id for d in store.deliveries_in(sc.scope_id)}, key=lambda a: int(a.split("_")[1]))
        for ad in ads:
            m = ad_scope_metrics(store, req, sc.scope_id, ad)
            lim = resolve_limit(store, sc.scope_id, ad, req.as_of)
            cap, note = _cap(sc, lim, m)
            rule = qualifying_rule(req.question, sc.language, m.secondary.status)
            facts.pairs.append(Pair(case_id, ad, sc, m, lim, cap, note, rule))
    return facts


def money(x: float | Decimal) -> str:
    x = float(x)
    return f"${x:,.0f}" if x == int(x) else f"${x:,.2f}"
