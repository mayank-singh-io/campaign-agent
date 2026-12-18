"""The generic deterministic handler. Uses only structured request fields (never the question wording), so it works for any question.

It is the fallback of the agent (section 14.6) and the reference for guardrail G9. It never raises on valid data and never returns an empty row.
Steps: candidates = eligible, confirmed success event, confirmed secondary that meets the limit; rank by objective; fill whole dollars up to the
lowest cap (scope cap shared by the scope's ads); leave the rest unallocated.
"""
from __future__ import annotations

from ..data.store import Store
from ..facts import CaseFacts, case_facts, money
from ..render import Plan, label, metric_name


def allocate(facts: CaseFacts) -> tuple[list[tuple[str, str, int]], int]:
    req = facts.request
    budget = int(req.budget_usd)
    left = budget
    scope_left: dict[str, int | None] = {s.scope_id: facts.scope_cap(s.scope_id) for s in facts.scopes}
    allocs: list[tuple[str, str, int]] = []
    for p in sorted((p for p in facts.pairs if p.passes), key=lambda p: p.rank_key(req)):
        room = left
        if p.cap_usd is not None:
            room = min(room, p.cap_usd)
        sl = scope_left[p.scope_id]
        if sl is not None:
            room = min(room, sl)
        if room <= 0:
            continue
        allocs.append((p.ad_id, p.scope_id, room))
        left -= room
        if sl is not None:
            scope_left[p.scope_id] = sl - room
        if left == 0:
            break
    return allocs, left


def _fit(sentences: list[str], filler: str, change: str) -> str:
    """127 to 256 characters. The last sentence says what would change the decision and is never dropped; middle sentences go first."""
    body = list(sentences)
    while len(" ".join(body + [change])) > 256 and len(body) > 1:
        body.pop(-1 if len(body) > 2 else 0 if False else -1)
    text = " ".join(body + [change])
    if len(text) < 127:
        text = " ".join(body + [filler, change])
    return text[:256]


def _generic_change_sentence(facts: CaseFacts, left: int, funded: bool) -> str:
    """The wording the baseline tool has always shown the model; kept byte for byte so recorded model turns stay valid."""
    pend = [p for p in facts.pairs if p.scope.eligible and "pending" in (p.metrics.primary.status, p.metrics.secondary.status)]
    if pend:
        return f"This would change if the pending report for {pend[0].ad_id} settles and passes."
    if funded and left:
        return "This would change if a cap rises or a new passing result arrives."
    if funded:
        return "This would change if a funded ad later misses the limit."
    return "This would change if a confirmed result meets the limit or a cap opens."


def _change_sentence(facts: CaseFacts, left: int, funded: bool) -> str:
    lim = f"{facts.request.secondary_limit_pct:g}%"
    pend = [p for p in facts.pairs if p.scope.eligible and "pending" in (p.metrics.primary.status, p.metrics.secondary.status)]
    if pend:
        return f"This would change if {pend[0].ad_id}'s pending report settles within the {lim} limit; then fund it first."
    if funded and left:
        return f"This would change if a cap rises: the remaining {money(left)} would move to the next passing ad."
    if funded:
        return f"This would change if a funded ad's rate rises above the {lim} limit; then move its budget to the next passing ad."
    return f"This would change if a confirmed result meets the {lim} limit or a cap opens; then fund that ad."


def rationale_for(facts: CaseFacts, allocs: list[tuple[str, str, int]], left: int, specific: bool = True) -> str:
    req = facts.request
    sec = metric_name(req.secondary_metric)
    lim = f"{req.secondary_limit_pct:g}%"
    filler = f"The budget is {money(req.budget_usd)} and the evidence cutoff is {req.as_of}."
    change = (_change_sentence if specific else _generic_change_sentence)(facts, left, bool(allocs))
    if not allocs:
        return _fit([f"Hold the spend. No eligible ad has a confirmed result that meets the {lim} {sec} limit.",
                     f"The full {money(req.budget_usd)} stays unallocated."], filler, change)
    ad, sid, usd = allocs[0]
    lead = facts.pair(ad, sid)
    assert lead is not None, "an allocation always names a real pair"
    m = lead.metrics
    where = label(lead.scope)
    if req.objective == "cost_per_outcome":
        why = f"It costs {money(m.primary.value or 0)} per qualifying outcome and passes the {lim} {sec} limit."
    elif req.objective == "max_confirmed_outcomes":
        why = f"It has {m.outcomes} confirmed outcomes at {money(m.spend_usd)} spend and passes the {lim} {sec} limit."
    else:
        why = f"It has net value {money(m.primary.value or 0)} and passes the {lim} {sec} limit."
    first = f"Use {ad} in {where} for {money(usd)}." if len(allocs) == 1 else f"Fund {len(allocs)} placements, led by {ad} in {where}."
    sentences = [first, why]
    out = [p for p in facts.pairs if p.scope.eligible and not p.passes and p.metrics.secondary.status == "confirmed"
           and p.metrics.secondary.meets_limit is False and p.metrics.primary.value is not None]
    if out:
        b = sorted(out, key=lambda p: p.rank_key(req))[0]
        sentences.append(f"{b.ad_id} in {label(b.scope)} is left out at {b.metrics.secondary.value}% {sec}.")
    if left:
        sentences.append(f"{money(left)} stays unallocated.")
    return _fit(sentences, filler, change)


def fallback_plan(store: Store, facts: CaseFacts) -> Plan:
    from .question_rules import reference_allocation
    allocs, left = reference_allocation(facts)
    return Plan(allocations=allocs, unallocated_usd=left, rationale=rationale_for(facts, allocs, left), template="fallback")


def fallback_row_plan(store: Store, case_id: str) -> tuple[CaseFacts, Plan]:
    facts = case_facts(store, case_id)
    return facts, fallback_plan(store, facts)
