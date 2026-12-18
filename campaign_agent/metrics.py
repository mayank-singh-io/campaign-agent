"""The metrics kernel: one place that turns reports into the numbers a decision uses. Money sums are exact Decimal; the two divisions (cost per outcome, rate) round like Python's round(), which the samples show.

For one (ad, scope) in one case it pools that ad's deliveries in that scope and returns the primary metric (the request's objective)
and the secondary metric (the client's limit), each with a status: confirmed | pending | partial_window | unavailable.
It only reads rows visible at `as_of` and only the request's own `success_event` and `secondary_metric`.
"""
from __future__ import annotations

import operator as _op
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, cast

from .data.models import Delivery, Request
from .data.models import Secondary as SecondaryRow
from .data.store import PENDING, SETTLED, Store
from .evidence import PARTIAL_WINDOW, UNAVAILABLE, resolve_outcome

CONFIRMED = "confirmed"
CENT = Decimal("0.01")
OPERATORS = {"<=": _op.le, ">=": _op.ge, "<": _op.lt, ">": _op.gt}


def D(x: Any) -> Decimal:
    """Exact Decimal from an int, a float read from the database, or a string (floats go through repr so 0.1 stays 0.1)."""
    return x if isinstance(x, Decimal) else Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def q2(x: Decimal) -> Decimal:
    return x.quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Primary:
    name: str                  # the request objective
    unit: str                  # USD or count
    value: Decimal | None
    status: str


@dataclass(frozen=True)
class Secondary:
    name: str
    status: str
    value: Decimal | None      # percent, 2 decimals
    operator: str
    limit: Decimal | None
    meets_limit: bool | None
    numerator: int | None
    denominator: int | None
    window_days: int | None = None


@dataclass(frozen=True)
class AdScopeMetrics:
    case_id: str
    ad_id: str
    scope_id: str
    delivery_ids: tuple[str, ...]
    spend_usd: Decimal
    outcomes: int | None       # None while pending or unavailable
    outcome_status: str
    primary: Primary
    secondary: Secondary
    outcome_report_ids: tuple[str, ...] = ()
    secondary_report_ids: tuple[str, ...] = ()
    pending_until: tuple[str, ...] = field(default=())   # settles_on dates of pending reports, for the rationale


def meets(value: Decimal, op: str, limit: Decimal) -> bool:
    return OPERATORS[op](value, limit)


def py_round2(x: float) -> Decimal:
    """Python's own round(x, 2) on a float, as a Decimal. The 37 samples show this, not half-up: 41/8 = 5.125 is printed 5.12,
    73/8 = 9.125 is 9.12, 79/8 = 9.875 is 9.88 (11 of 11 exact ties, all x/8, agree with round-half-even on the float)."""
    return Decimal(repr(round(x, 2)))


def rate_pct(numerator: int, denominator: int) -> Decimal | None:
    """numerator / denominator x 100, rounded like Python's round(). A zero denominator has no rate (status unavailable)."""
    if denominator == 0:
        return None
    return py_round2(numerator / denominator * 100)


def stressed_rate(numerator: int, denominator: int, extra: int) -> Decimal | None:
    """Rate if `extra` more bad events landed in the same reviewed group (the denominator does not change)."""
    return rate_pct(numerator + extra, denominator)


def primary_value(req: Request, spend: Decimal, outcomes: int) -> tuple[Decimal | None, str]:
    """(value, unit) for the request's objective."""
    if req.objective == "cost_per_outcome":
        return (py_round2(float(spend) / outcomes) if outcomes > 0 else None), "USD"
    if req.objective == "max_confirmed_outcomes":
        return Decimal(outcomes), "count"
    if req.objective == "net_value":
        gain = Decimal(outcomes) * D(req.outcome_value_usd or 0)
        cost = Decimal(outcomes) * D(req.incentive_cost_usd or 0)
        return q2(gain - spend - cost), "USD"
    raise ValueError(f"unknown objective {req.objective!r}")


def _combine(statuses: list[str]) -> str:
    """One status for several pooled reports: any pending makes it pending, else any partial, else any unavailable."""
    for s in (PENDING, PARTIAL_WINDOW, UNAVAILABLE, "absent"):
        if s in statuses:
            return s
    return SETTLED


def ad_scope_metrics(store: Store, req: Request, scope_id: str, ad_id: str, deliveries: list[Delivery] | None = None) -> AdScopeMetrics:
    """Pool every delivery of `ad_id` in `scope_id` and compute both metrics at the request's as_of."""
    if deliveries is None:
        deliveries = [d for d in store.deliveries_in(scope_id) if d.ad_id == ad_id]
    spend = sum((D(d.spend_usd) for d in deliveries), Decimal(0))

    outs = [resolve_outcome(store, d.delivery_id, req.success_event, req.as_of) for d in deliveries]
    o_status = _combine([o.status for o in outs]) if outs else "absent"
    outcomes = sum(o.value or 0 for o in outs) if o_status in (SETTLED, PARTIAL_WINDOW) else None
    pending_dates = [o.row.settles_on for o in outs if o.status == PENDING and o.row and o.row.settles_on]
    if outcomes is not None:
        value, unit = primary_value(req, spend, outcomes)
        p_status = CONFIRMED if o_status == SETTLED else o_status
        if value is None:
            p_status = UNAVAILABLE          # nothing to divide by
    else:
        unit = "count" if req.objective == "max_confirmed_outcomes" else "USD"
        value, p_status = None, (PENDING if o_status == PENDING else UNAVAILABLE)
    primary = Primary(req.objective, unit, value, p_status)

    reads = [store.secondary(d.delivery_id, req.secondary_metric, req.as_of) for d in deliveries]
    s_status = _combine([r.status for r in reads]) if reads else "absent"
    limit = D(req.secondary_limit_pct) if req.secondary_limit_pct is not None else None
    num = den = None
    s_value = meets_limit = None
    window = None
    if s_status == SETTLED:
        rows = [cast(SecondaryRow, r.row) for r in reads]
        num = sum(r.numerator or 0 for r in rows)
        den = sum(r.denominator or 0 for r in rows)
        window = rows[0].window_days
        s_value = rate_pct(num, den)
        if s_value is None:
            s_status = UNAVAILABLE
        elif limit is not None:
            meets_limit = meets(s_value, req.secondary_operator, limit)
        s_status = CONFIRMED if s_status == SETTLED else s_status
    elif s_status == PENDING:
        pending_dates += [cast(str, cast(SecondaryRow, r.row).settles_on) for r in reads if r.status == PENDING and r.row is not None and cast(SecondaryRow, r.row).settles_on]
        known = [cast(SecondaryRow, r.row) for r in reads if r.row is not None]
        if known:
            den = sum(r.denominator or 0 for r in known)  # the denominator is already known while the numerator is pending
    secondary = Secondary(req.secondary_metric, s_status if s_status != "absent" else UNAVAILABLE, s_value, req.secondary_operator,
                          limit, meets_limit, num, den if s_status != PENDING else None, window)
    return AdScopeMetrics(
        case_id=req.case_id, ad_id=ad_id, scope_id=scope_id, delivery_ids=tuple(d.delivery_id for d in deliveries),
        spend_usd=spend, outcomes=outcomes, outcome_status=o_status, primary=primary, secondary=secondary,
        outcome_report_ids=tuple(o.row.report_id for o in outs if o.row),
        secondary_report_ids=tuple(r.row.report_id for r in reads if r.row), pending_until=tuple(sorted(set(pending_dates))))


def case_metrics(store: Store, case_id: str, eligible_only: bool = True) -> list[AdScopeMetrics]:
    """Metrics for every (scope, ad) that has deliveries in the case, in scope then ad order."""
    req = store.requests[case_id]
    out = []
    for sc in sorted(store.scopes_for(case_id), key=lambda s: int(s.scope_id.split("_")[1])):
        if eligible_only and not sc.eligible:
            continue
        ads = sorted({d.ad_id for d in store.deliveries_in(sc.scope_id)}, key=lambda a: int(a.split("_")[1]))
        out += [ad_scope_metrics(store, req, sc.scope_id, ad) for ad in ads]
    return out
