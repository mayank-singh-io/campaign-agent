"""M2: free-text classification, limit resolution, outcome resolution."""
import collections
import sqlite3

import pytest

from campaign_agent.config import DATASET_DIR
from campaign_agent.data.store import ABSENT, PENDING, SETTLED, Store
from campaign_agent.evidence import PARTIAL_WINDOW, UNAVAILABLE, resolve_limit, resolve_outcome
from campaign_agent.freetext.definitions import classify_definition
from campaign_agent.freetext.limits import classify_limit
from campaign_agent.ids import resolve as rid


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


def _sql_all(db, query):
    """Run a read-only query straight on one of the dataset's SQLite files (an answer that does not go through the loader under test)."""
    con = sqlite3.connect(f"file:{(DATASET_DIR / db).as_posix()}?mode=ro", uri=True)
    try:
        return con.execute(query).fetchall()
    finally:
        con.close()


def _sql_one(db, query):
    return _sql_all(db, query)[0][0]


@pytest.mark.parametrize("text,validity", [
    ("Signed indivisible booking for the next window: $40 total, one market and ad.", "SIGNED"),
    ("Earlier provisional quote. The signed quote supersedes it.", "SUPERSEDED"),
    ("Provisional sign-off pending review.", "PROVISIONAL"),
    ("Next-cycle revision: not approved for the current booking.", "NOT_APPROVED"),
    ("Next allocation window opens later.", "FUTURE"),
    ("Approved for this variant.", "APPROVED"),
    ("Revised placement clearance after a recheck.", "REVISED"),
    ("Preliminary draft, superseded by the signed handoff.", "SUPERSEDED"),
    ("Cross-check this unit against the same placement sign-off. Inventory confirmed for this unit.", "CURRENT_NOTE"),
])
def test_limit_validity_rules(text, validity):
    assert classify_limit(text).validity == validity


def test_limit_fields_extracted():
    t = classify_limit("Signed indivisible booking: $40 total, one market and ad. Not a per-arm test fee. No partial placement.")
    assert t.fields == {"booking_total_usd": 40.0, "no_partial_placement": True, "not_a_test_fee": True}
    c = classify_limit("Signed account finance terms for this full $90 booking. Contribution is $15 per qualifying order.")
    assert c.fields["contribution_per_order_usd"] == 15.0 and "contribution" in c.kinds
    assert "contribution" not in classify_limit("Updated operations approval for stock and contribution by item.").kinds


@pytest.mark.parametrize("text,cls", [
    ("The cohort review is still open.", "PENDING"),
    ("Final deduplicated count after reconciliation.", "FINAL"),
    ("Placeholder figure from a dashboard. A signed report will replace it.", "PLACEHOLDER"),
    (rid("Planning deck labels this result as ad_{1} across two delivery records. This is a planning attribution."), "PLACEHOLDER"),
    ("Counts sessions. The last day is a partial export.", "PARTIAL"),
    ("Counts clicks over seven days.", "METRIC_DEF"),
    ("Signed review replacing the cumulative snapshot. Exclusions include a wrong item.", "FINAL"),
    (None, "DEFINITION"),
])
def test_definition_rules(text, cls):
    assert classify_definition(text).cls == cls


def test_no_unknown_strings_anywhere(store):
    assert not [l.reason for l in store._limits if classify_limit(l.reason).validity == "UNKNOWN"]
    assert not [o.measurement_definition for o in store._outcomes
                if o.measurement_definition and classify_definition(o.measurement_definition).cls == "UNKNOWN"]


def test_pending_text_matches_settles_on_exactly(store):
    assert all((classify_definition(o.measurement_definition).cls == "PENDING") == (o.settles_on is not None) for o in store._outcomes)


def test_date_rule_and_text_rule_agree_everywhere(store):
    groups = collections.defaultdict(list)
    for l in store._limits:
        groups[(l.scope_id, l.ad_id)].append(l)
    assert len(groups) == _sql_one("ad_limits.sqlite", "select count(*) from (select distinct scope_id, ad_id from ad_limits)")
    for (sid, ad), rows in groups.items():
        a = store.requests[store.scopes[sid].case_id].as_of
        visible = store.visible_limits(sid, ad, a)
        res = resolve_limit(store, sid, ad, a)
        assert res.winner is not None and res.winner is visible[-1], (sid, ad)


def _groups_at_as_of(store):
    """Every (scope, ad) that has limit rows, with the as_of of the request that owns the scope and its resolution."""
    seen = {(l.scope_id, l.ad_id) for l in store._limits}
    for sid, ad in sorted(seen):
        a = store.requests[store.scopes[sid].case_id].as_of
        yield sid, ad, a, resolve_limit(store, sid, ad, a)


def test_a_superseded_row_loses_to_a_usable_one(store):
    """Where a visible row is rejected as superseded, the winner is a usable row and its own max spend is what the resolution reports."""
    found = [(sid, ad, res) for sid, ad, a, res in _groups_at_as_of(store) if any(why == "superseded" for _, why in res.rejected)]
    assert found
    for sid, ad, res in found:
        assert res.winner is not None and classify_limit(res.winner.reason).usable, (sid, ad)
        assert res.max_spend_usd == res.winner.max_spend_usd
        assert all(l.limit_id != res.winner.limit_id for l, _ in res.rejected)


def test_future_rows_are_hidden_by_date_not_used(store):
    found = [(a, res) for _, _, a, res in _groups_at_as_of(store) if res.hidden_by_date]
    assert found
    for a, res in found:
        assert res.winner is None or (res.winner.reported_on <= a and res.winner.effective_on <= a)
        assert all(h.effective_on > a or h.reported_on > a for h in res.hidden_by_date)


def test_remaining_capacity_rows(store):
    with_capacity = [res for _, _, _, res in _groups_at_as_of(store) if res.winner is not None and res.winner.remaining_capacity is not None]
    assert with_capacity
    assert all(r.remaining_capacity == r.winner.remaining_capacity and r.max_spend_usd == r.winner.max_spend_usd for r in with_capacity)
    closed = [l for l in store._limits if l.remaining_capacity == 0]
    assert len(closed) == _sql_one("ad_limits.sqlite", "select count(*) from ad_limits where remaining_capacity = 0") and all(l.max_spend_usd == 0 for l in closed)


def test_null_scope_cap_counts(store):
    nul = [s for s in store.scopes.values() if s.case_id and s.eligible and s.max_spend_usd is None]
    with_rows = {r[0] for r in _sql_all("ad_limits.sqlite", "select distinct scope_id from ad_limits")}
    without = [s for s in nul if s.scope_id not in with_rows]
    assert nul and without and len(without) < len(nul)
    assert all(not store.all_limits(s.scope_id) for s in without) and all(store.all_limits(s.scope_id) for s in nul if s.scope_id in with_rows)


def _find_outcome(store, want_status):
    """Find, by its status, a delivery event the resolver reports at its request's as_of: (delivery_id, event, as_of, resolution)."""
    for cid, req in store.requests.items():
        for sc in store.scopes_for(cid):
            for d in store.deliveries_in(sc.scope_id):
                for ev in sorted({o.event for o in store._out_by_deliv.get(d.delivery_id, [])}):
                    res = resolve_outcome(store, d.delivery_id, ev, req.as_of)
                    if res.status == want_status:
                        return d.delivery_id, ev, req.as_of, res
    raise AssertionError(f"no {want_status} outcome in the dataset")


def test_outcome_pending_then_final(store):
    assert _find_outcome(store, PENDING)[3].value is None
    d, ev, a, res = _find_outcome(store, SETTLED)
    assert res.value == res.row.count and res.value is not None


def test_outcome_placeholder_partial_and_absent(store):
    assert _find_outcome(store, UNAVAILABLE)[3].status == UNAVAILABLE
    res = _find_outcome(store, PARTIAL_WINDOW)[3]
    assert res.value == res.row.count and res.value is not None
    d, ev, a, _ = _find_outcome(store, SETTLED)
    assert resolve_outcome(store, d, "no_such_event_name", a).status == ABSENT


def test_placeholder_never_beats_a_final_report(store):
    n = 0
    for cid, req in store.requests.items():
        for sc in store.scopes_for(cid):
            for d in store.deliveries_in(sc.scope_id):
                visible = store.visible_outcomes(d.delivery_id, req.as_of)
                for ev in {o.event for o in visible}:
                    kinds = {classify_definition(o.measurement_definition).cls for o in visible if o.event == ev}
                    if "PLACEHOLDER" in kinds and "FINAL" in kinds:
                        n += 1
                        res = resolve_outcome(store, d.delivery_id, ev, req.as_of)
                        assert res.status == SETTLED and classify_definition(res.row.measurement_definition).cls == "FINAL"
    assert n >= 1
