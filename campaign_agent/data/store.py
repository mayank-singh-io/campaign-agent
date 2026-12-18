"""Read-only access to the dataset, with `as_of` visibility applied in ONE place.

Visibility rules (from AGENTS.md and output_json.md):
  * outcome / secondary / A-B / video-segment rows are visible when reported_on <= as_of
  * ad_limits rows are visible when BOTH effective_on and reported_on are <= as_of
  * a visible report whose count is blank and whose settles_on is after as_of is PENDING
    (value unknown today), even though its reported_on is already in the past
"""
from __future__ import annotations

import csv
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .briefs import load_briefs
from .models import AbArm, Ad, AdLimit, Brief, Delivery, Outcome, Request, Scope, Secondary, Segment

SETTLED, PENDING, OVERDUE, ABSENT = "settled", "pending", "overdue", "absent"


@dataclass(frozen=True)
class Reading:
    """The best visible report for one (delivery, event|metric) at a given as_of."""
    status: str                      # settled | pending | overdue | absent
    row: Outcome | Secondary | None  # the row that decides the status (None if absent)

    @property
    def value_known(self) -> bool:
        return self.status == SETTLED


def _num(s: str) -> float | None:
    return float(s) if s not in ("", None) else None


def _rows(db: Path, table: str) -> list[sqlite3.Row]:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)  # read-only: the dataset must stay untouched
    con.row_factory = sqlite3.Row
    try:
        return con.execute(f"SELECT * FROM {table}").fetchall()
    finally:
        con.close()


def _group(rows: Any, key: Any) -> dict[Any, list[Any]]:
    out = defaultdict(list)
    for r in rows:
        out[key(r)].append(r)
    return out


def _case_num(case_id: str) -> int:
    return int(case_id.split("_")[1])


def _reading(rows: list[Any], as_of: str, value: Any) -> Reading:
    """rows are visible, same (delivery, event|metric), sorted by reported_on. The latest one decides."""
    if not rows:
        return Reading(ABSENT, None)
    latest = rows[-1]
    if value(latest) is not None:
        return Reading(SETTLED, latest)
    if latest.settles_on and latest.settles_on > as_of:
        return Reading(PENDING, latest)
    return Reading(OVERDUE, latest)  # blank count but its settle date has passed: never expected, counted by tests


class Store:
    def __init__(self, dataset_dir: Path) -> None:
        d = Path(dataset_dir)
        self.dataset_dir = d
        self.briefs: dict[str, Brief] = load_briefs(d / "campaign_briefs")

        self.requests: dict[str, Request] = {}
        self.sample_ids: set[str] = set()
        for name, is_sample in (("marketing_requests.csv", False), ("sample_marketing_requests.csv", True)):
            with (d / name).open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    req = Request(r["case_id"], r["campaign_id"], r["question"], r["as_of"], r["decision_deadline"],
                                  float(r["budget_usd"]), r["objective"], r["success_event"], _num(r["outcome_value_usd"]),
                                  _num(r["incentive_cost_usd"]), r["secondary_metric"], r["secondary_operator"],
                                  _num(r["secondary_limit_pct"]))
                    if req.case_id in self.requests:
                        raise ValueError(f"duplicate case id {req.case_id}")
                    self.requests[req.case_id] = req
                    if is_sample:
                        self.sample_ids.add(req.case_id)

        self.ads = {r["ad_id"]: Ad(**dict(r)) for r in _rows(d / "ads.sqlite", "ads")}
        self.scopes = {r["scope_id"]: Scope(**{**dict(r), "eligible": None if r["eligible"] is None else bool(r["eligible"])})
                       for r in _rows(d / "case_scopes.sqlite", "case_scopes")}
        self.deliveries = {r["delivery_id"]: Delivery(**dict(r)) for r in _rows(d / "delivery_report.sqlite", "delivery_report")}
        self._outcomes = [Outcome(**dict(r)) for r in _rows(d / "outcome_reports.sqlite", "outcome_reports")]
        self._secondaries = [Secondary(**dict(r)) for r in _rows(d / "secondary_reports.sqlite", "secondary_reports")]
        self._limits = [AdLimit(**dict(r)) for r in _rows(d / "ad_limits.sqlite", "ad_limits")]
        self._arms = [AbArm(**dict(r)) for r in _rows(d / "ab_tests.sqlite", "ab_tests")]
        self._segments = [Segment(**dict(r)) for r in _rows(d / "video_segment_metrics.sqlite", "video_segment_metrics")]

        self._scopes_by_case: dict[str, list[Scope]] = defaultdict(list)
        for s in self.scopes.values():
            if s.case_id:
                self._scopes_by_case[s.case_id].append(s)
        self._deliv_by_scope = _group(self.deliveries.values(), lambda r: r.scope_id)
        self._out_by_deliv = _group(self._outcomes, lambda r: r.delivery_id)
        self._sec_by_deliv = _group(self._secondaries, lambda r: r.delivery_id)
        self._seg_by_deliv = _group(self._segments, lambda r: r.delivery_id)
        self._limits_by_scope = _group(self._limits, lambda r: r.scope_id)
        self._arms_by_deliv = _group(self._arms, lambda r: r.delivery_id)
        self._arms_by_cmp = _group(self._arms, lambda r: r.comparison_id)

    # ---- requests -----------------------------------------------------------------------------------------------
    def scored_ids(self) -> list[str]:
        return sorted((c for c in self.requests if c not in self.sample_ids), key=_case_num)

    def sample_case_ids(self) -> list[str]:
        return sorted(self.sample_ids, key=_case_num)

    def brief_for(self, case_id: str) -> Brief:
        return self.briefs[self.requests[case_id].campaign_id]

    # ---- structure (not date dependent) -------------------------------------------------------------------------
    def scopes_for(self, case_id: str) -> list[Scope]:
        return list(self._scopes_by_case.get(case_id, ()))

    def deliveries_in(self, scope_id: str) -> list[Delivery]:
        return list(self._deliv_by_scope.get(scope_id, ()))

    def peer_deliveries(self, campaign_id: str) -> list[Delivery]:
        """Deliveries of peer (competitor) ads tied to a campaign. They live in scopes with no case_id."""
        return [dv for dv in self.deliveries.values()
                if self.ads[dv.ad_id].ad_source == "peer" and self.ads[dv.ad_id].campaign_id == campaign_id]

    # ---- as_of dependent ----------------------------------------------------------------------------------------
    def visible_outcomes(self, delivery_id: str, as_of: str) -> list[Outcome]:
        return sorted((r for r in self._out_by_deliv.get(delivery_id, ()) if r.reported_on <= as_of),
                      key=lambda r: (r.event, r.reported_on))

    def visible_secondaries(self, delivery_id: str, as_of: str) -> list[Secondary]:
        return sorted((r for r in self._sec_by_deliv.get(delivery_id, ()) if r.reported_on <= as_of),
                      key=lambda r: (r.metric, r.reported_on))

    def outcome(self, delivery_id: str, event: str, as_of: str) -> Reading:
        return _reading([r for r in self.visible_outcomes(delivery_id, as_of) if r.event == event], as_of, lambda r: r.count)

    def secondary(self, delivery_id: str, metric: str, as_of: str) -> Reading:
        return _reading([r for r in self.visible_secondaries(delivery_id, as_of) if r.metric == metric], as_of, lambda r: r.numerator)

    def visible_limits(self, scope_id: str, ad_id: str, as_of: str) -> list[AdLimit]:
        return sorted((r for r in self._limits_by_scope.get(scope_id, ())
                       if r.ad_id == ad_id and r.effective_on <= as_of and r.reported_on <= as_of),
                      key=lambda r: (r.effective_on, r.reported_on, r.limit_id))

    def all_limits(self, scope_id: str) -> list[AdLimit]:
        """Every row for the scope, visible or not. Only for diagnostics and tests, never for decisions."""
        return list(self._limits_by_scope.get(scope_id, ()))

    def visible_arms(self, delivery_id: str, as_of: str) -> list[AbArm]:
        return [r for r in self._arms_by_deliv.get(delivery_id, ()) if r.reported_on <= as_of]

    def comparison_arms(self, comparison_id: str, as_of: str) -> list[AbArm]:
        return [r for r in self._arms_by_cmp.get(comparison_id, ()) if r.reported_on <= as_of]

    def visible_segments(self, delivery_id: str, as_of: str) -> list[Segment]:
        return sorted((r for r in self._seg_by_deliv.get(delivery_id, ()) if r.reported_on <= as_of),
                      key=lambda r: (r.segment_start_ms, r.reported_on))
