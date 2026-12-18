"""Resolve the ONE row that counts for a limit or an outcome, and say why. Builds on the data layer and the text classifiers."""
from __future__ import annotations

from dataclasses import dataclass, field

from .data.models import AdLimit, Outcome
from .data.store import ABSENT, PENDING, SETTLED, Store
from .freetext.definitions import classify_definition
from .freetext.limits import LimitText, classify_limit

PARTIAL_WINDOW, UNAVAILABLE = "partial_window", "unavailable"


@dataclass(frozen=True)
class LimitResolution:
    winner: AdLimit | None
    text: LimitText | None
    rejected: tuple[tuple[AdLimit, str], ...] = ()   # (row, why it was not used) for the trace
    hidden_by_date: tuple[AdLimit, ...] = ()

    @property
    def max_spend_usd(self) -> float | None:
        return self.winner.max_spend_usd if self.winner else None

    @property
    def remaining_capacity(self) -> int | None:
        return self.winner.remaining_capacity if self.winner else None


def resolve_limit(store: Store, scope_id: str, ad_id: str, as_of: str) -> LimitResolution:
    """Visible by date, usable by text, latest (effective_on, reported_on, id) wins. No usable row = no ad-level cap."""
    visible = store.visible_limits(scope_id, ad_id, as_of)
    hidden = tuple(l for l in store.all_limits(scope_id) if l.ad_id == ad_id and l not in visible)
    usable, rejected = [], []
    for l in visible:
        t = classify_limit(l.reason)
        if t.usable:
            usable.append((l, t))
        else:
            rejected.append((l, t.validity.lower()))
    if not usable:
        return LimitResolution(None, None, tuple(rejected), hidden)
    win, text = usable[-1]
    rejected += [(l, "older than the winner") for l, _ in usable[:-1]]
    return LimitResolution(win, text, tuple(rejected), hidden)


@dataclass(frozen=True)
class OutcomeResolution:
    status: str                    # settled | pending | partial_window | unavailable | absent
    row: Outcome | None
    note: str = ""                 # why, in words, for the trace
    ignored: tuple[Outcome, ...] = field(default=())

    @property
    def value(self) -> int | None:
        return self.row.count if self.status in (SETTLED, PARTIAL_WINDOW) and self.row else None


def resolve_outcome(store: Store, delivery_id: str, event: str, as_of: str) -> OutcomeResolution:
    """Among visible rows: latest usable one wins; else a still-open review is pending; else partial; else a placeholder is unavailable."""
    rows = [r for r in store.visible_outcomes(delivery_id, as_of) if r.event == event]
    if not rows:
        return OutcomeResolution(ABSENT, None, "no report visible at as_of")
    rows.sort(key=lambda r: (r.reported_on, r.report_id))
    cls = {r.report_id: classify_definition(r.measurement_definition).cls for r in rows}
    usable = [r for r in rows if cls[r.report_id] in ("FINAL", "DEFINITION", "METRIC_DEF") and r.count is not None]
    ignored = lambda keep: tuple(r for r in rows if r is not keep)
    if usable:
        win = usable[-1]
        return OutcomeResolution(SETTLED, win, f"latest usable report ({cls[win.report_id].lower()})", ignored(win))
    pend = [r for r in rows if cls[r.report_id] == "PENDING" or (r.count is None and r.settles_on and r.settles_on > as_of)]
    if pend:
        return OutcomeResolution(PENDING, pend[-1], f"settles on {pend[-1].settles_on}, after as_of", ignored(pend[-1]))
    part = [r for r in rows if cls[r.report_id] == "PARTIAL" and r.count is not None]
    if part:
        return OutcomeResolution(PARTIAL_WINDOW, part[-1], "export covers only part of the window", ignored(part[-1]))
    return OutcomeResolution(UNAVAILABLE, rows[-1], f"only {cls[rows[-1].report_id].lower()} reports are visible", ignored(rows[-1]))
