"""Independent checks of finished rows against the published contract and the facts. Used by the run, the tests and the evaluator.

Returns a list of (case_id, code, message). An empty list means the file is valid. Nothing here trusts how the row was produced.
"""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .data.store import Store
from .facts import CaseFacts, case_facts
from .render import HEADER, evidence_registry

STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}
SECRET = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,}|GEMINI_API_KEY)")


def read_rows(path: Path) -> list[dict[str, str]]:
    raw = Path(path).read_bytes()
    if b"\r" in raw:
        raise ValueError("output has CR characters; it must use LF line endings")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def validate_rows(store: Store, rows: list[dict[str, str]], expected_ids: list[str]) -> list[tuple[str, str, str]]:
    errs: list[tuple[str, str, str]] = []
    add = lambda cid, code, msg: errs.append((cid, code, msg))
    by_id: dict[str, dict] = {}
    for r in rows:
        if r["case_id"] in by_id:
            add(r["case_id"], "duplicate", "case id appears twice")
        by_id[r["case_id"]] = r
    for cid in expected_ids:
        if cid not in by_id:
            add(cid, "missing", "no row for this scored case")
    for cid in by_id:
        if cid not in expected_ids:
            add(cid, "extra", "row for a case that is not in the scored set")
    for cid in expected_ids:
        row = by_id.get(cid)
        if row is None:
            continue
        try:
            _check_row(store, case_facts(store, cid), row, add)
        except Exception as e:  # a malformed row must be reported, not crash the validator
            add(cid, "unreadable", f"{type(e).__name__}: {e}")
    return errs


Add = Callable[[str, str, str], Any]
Cells = dict[str, list[dict[str, Any]]]


def _parse_cells(r: dict[str, str], add: Add) -> Cells | None:
    """The five JSON columns as lists, or None after reporting the first schema, secret or JSON problem that makes the rest of the checks meaningless."""
    cid = r["case_id"]
    for col in HEADER:
        if r.get(col) is None:
            add(cid, "schema", f"missing column {col}")
            return None
    if not r["rationale"].strip():
        add(cid, "empty", "rationale is empty")
    if SECRET.search(" ".join(r.values())):
        add(cid, "secret", "secret-like string in the row")
    cells: Cells = {}
    for col in HEADER[1:2] + HEADER[3:7]:
        try:
            cells[col] = json.loads(r[col])
        except json.JSONDecodeError:
            add(cid, "json", f"{col} is not valid JSON")
            return None
        if not isinstance(cells[col], list):
            add(cid, "json", f"{col} is not a list")
            return None
        if json.dumps(cells[col], separators=(",", ":"), ensure_ascii=False) != r[col]:
            add(cid, "style", f"{col} is not compact JSON")
    return cells


def _check_allocations(facts: CaseFacts, cid: str, allocs: list[dict[str, Any]], un: float, add: Add) -> None:
    """Whole dollars, real delivery pairs, eligibility, caps, qualification and the budget identity."""
    req = facts.request
    total = 0
    scope_tot: dict[str, int] = {}
    for a in allocs:
        ad, sid, usd = a.get("ad_variant_id"), a.get("scope", {}).get("scope_id"), a.get("allocation_usd")
        if not isinstance(usd, int) or usd <= 0:
            add(cid, "whole_dollar", f"{ad}/{sid} allocation {usd!r} is not a positive whole dollar")
            continue
        total += usd
        scope_tot[sid] = scope_tot.get(sid, 0) + usd
        p = facts.pair(ad or "", sid or "")
        if p is None:
            add(cid, "unknown_pair", f"{ad} has no delivery in {sid} of this case")
            continue
        if not p.scope.eligible:
            add(cid, "ineligible", f"{sid} is not eligible")
        if p.cap_usd is not None and usd > p.cap_usd:
            add(cid, "cap", f"{ad}/{sid} gets ${usd}, cap is ${p.cap_usd} ({p.cap_note})")
        if not p.passes:
            add(cid, "unqualified", f"{ad}/{sid} is funded but {p.blocker}")
    for sid, tot in scope_tot.items():
        cap = facts.scope_cap(sid)
        if cap is not None and tot > cap:
            add(cid, "scope_cap", f"{sid} gets ${tot}, scope cap is ${cap}")
    if abs(total + un - req.budget_usd) > 1e-9 or un < 0:
        add(cid, "budget", f"{total} + {un} != budget {req.budget_usd}")


def _check_metrics(facts: CaseFacts, cid: str, metrics: list[dict[str, Any]], add: Add) -> None:
    """Every metric row belongs to a real pair, uses a known status, and pending or unavailable values stay empty."""
    for m in metrics:
        p = facts.pair(m.get("ad_variant_id") or "", m.get("scope", {}).get("scope_id") or "")
        if p is None:
            add(cid, "metric_pair", "metric row for an unknown (ad, scope)")
            continue
        for k in ("primary", "secondary"):
            st = m[k]["status"]
            if st not in STATUSES:
                add(cid, "status", f"{k} status {st!r}")
            if st in ("pending", "unavailable") and m[k]["value"] is not None:
                add(cid, "pending_value", f"{k} is {st} but has a value")
        if m["secondary"]["status"] != "confirmed" and m["secondary"]["meets_limit"] is not None:
            add(cid, "meets_limit", "meets_limit set without a confirmed secondary")


def _check_evidence(store: Store, facts: CaseFacts, r: dict[str, str], refs: list[dict[str, Any]], add: Add) -> None:
    """Evidence starts with the case id, every cited id is visible at as_of and has a detail; the rationale length is only a sanity bound."""
    cid = r["case_id"]
    reg = evidence_registry(store, facts)
    if not refs or refs[0].get("source_id") != cid:
        add(cid, "evidence", "evidence must start with the case id")
    for e in refs:
        if e.get("source_id") not in reg:
            add(cid, "evidence", f"{e.get('source_id')} is not a record visible for this case at as_of")
        if not e.get("detail"):
            add(cid, "evidence", f"{e.get('source_id')} has no detail")
    n = len(r["rationale"])
    if not 20 <= n <= 600:      # the contract asks for a brief explanation; the samples are 127 to 256 characters, which is a style target, not a rule
        add(cid, "rationale_len", f"rationale has {n} characters")


def _check_row(store: Store, facts: CaseFacts, r: dict[str, str], add: Add) -> None:
    cid = r["case_id"]
    cells = _parse_cells(r, add)
    if cells is None:
        return
    try:
        un = float(r["unallocated_budget_usd"])
    except ValueError:
        add(cid, "budget", "unallocated_budget_usd is not a number")
        return
    _check_allocations(facts, cid, cells["allocations_json"], un, add)
    _check_metrics(facts, cid, cells["decision_metrics_json"], add)
    _check_evidence(store, facts, r, cells["evidence_refs_json"], add)


def validate_file(store: Store, path: Path, expected_ids: list[str]) -> list[tuple[str, str, str]]:
    return validate_rows(store, read_rows(path), expected_ids)
