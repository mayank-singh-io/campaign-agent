"""M1: data layer, as_of visibility, briefs."""
import csv
import re
import sqlite3
from datetime import date, timedelta

import pytest

from campaign_agent.config import DATASET_DIR
from campaign_agent.data.store import ABSENT, OVERDUE, PENDING, SETTLED, Store


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


def test_counts(store):
    def csv_rows(name):
        with (DATASET_DIR / name).open(encoding="utf-8", newline="") as f:
            return len(list(csv.DictReader(f)))

    def table_rows(db, table):
        con = sqlite3.connect(f"file:{(DATASET_DIR / db).as_posix()}?mode=ro", uri=True)
        try:
            return con.execute(f"select count(*) from {table}").fetchone()[0]
        finally:
            con.close()

    assert len(store.scored_ids()) == csv_rows("marketing_requests.csv")
    assert len(store.sample_case_ids()) == csv_rows("sample_marketing_requests.csv")
    assert len(store.briefs) == len(list((DATASET_DIR / "campaign_briefs").glob("*.md")))
    assert len(store.scopes) == table_rows("case_scopes.sqlite", "case_scopes")
    assert len(store.deliveries) == table_rows("delivery_report.sqlite", "delivery_report")
    assert len(store.ads) == table_rows("ads.sqlite", "ads")


def test_every_request_has_a_brief_and_scopes(store):
    for cid, r in store.requests.items():
        assert r.campaign_id in store.briefs, cid
        assert store.scopes_for(cid), cid


def test_brief_fields_parsed(store):
    def usd(text, label):
        return float(re.search(rf"\*\*{label}\*\*[^\n]*?USD\s*([\d,]+(?:\.\d+)?)", text).group(1).replace(",", ""))
    for path in sorted((DATASET_DIR / "campaign_briefs").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        b = store.briefs[re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", text).group(1)]      # parsed independently of the loader
        assert (b.total_budget_usd, b.testing_allowance_usd) == (usd(text, "Total budget"), usd(text, "Testing allowance"))
        assert b.brand and b.about and b.primary_metric
    for b in store.briefs.values():
        assert b.total_budget_usd > 0 and 0 < b.testing_allowance_usd < b.total_budget_usd and b.decision_deadline


def test_testing_allowance_never_binds_a_request(store):
    """Settles the M1 question: every request's block budget is below every brief's testing allowance,
    so the brief's allowance cannot cap a test. Test cost is limited by the request budget and the signed
    media prices in ad_limits instead (M2/M11)."""
    biggest_request = max(r.budget_usd for r in store.requests.values())
    smallest_allowance = min(b.testing_allowance_usd for b in store.briefs.values())
    assert biggest_request < smallest_allowance
    for r in store.requests.values():
        assert r.budget_usd <= store.briefs[r.campaign_id].testing_allowance_usd


def test_a_pending_secondary_is_visible_and_its_settled_row_is_hidden_until_it_is_reported(store):
    """Find, by property, every secondary reading that is pending at the request's as_of but has a settled row reported later."""
    found = 0
    for cid, req in store.requests.items():
        as_of = req.as_of
        next_day = (date.fromisoformat(as_of) + timedelta(days=1)).isoformat()
        for s in store.scopes_for(cid):
            for dv in store.deliveries_in(s.scope_id):
                for metric in sorted({r.metric for r in store.visible_secondaries(dv.delivery_id, as_of)}):
                    rd = store.secondary(dv.delivery_id, metric, as_of)
                    if rd.status != PENDING or store.secondary(dv.delivery_id, metric, next_day).status != SETTLED:
                        continue
                    found += 1
                    assert not rd.value_known and rd.row.numerator is None
                    assert all(r.reported_on <= as_of for r in store.visible_secondaries(dv.delivery_id, as_of))
    assert found > 0


def test_no_visible_row_is_dated_after_as_of(store):
    for cid in store.requests:
        a = store.requests[cid].as_of
        for s in store.scopes_for(cid):
            for dv in store.deliveries_in(s.scope_id):
                assert dv.delivery_date <= a, (cid, dv.delivery_id)
                assert all(r.reported_on <= a for r in store.visible_outcomes(dv.delivery_id, a))
                assert all(r.reported_on <= a for r in store.visible_secondaries(dv.delivery_id, a))
                assert all(r.reported_on <= a for r in store.visible_arms(dv.delivery_id, a))
                assert all(r.reported_on <= a for r in store.visible_segments(dv.delivery_id, a))
            for ad_id in {dv.ad_id for dv in store.deliveries_in(s.scope_id)} | {l.ad_id for l in store.all_limits(s.scope_id)}:
                for lim in store.visible_limits(s.scope_id, ad_id, a):
                    assert lim.effective_on <= a and lim.reported_on <= a


def test_no_overdue_blank_reports_anywhere(store):
    """A blank count whose settles_on is not after as_of would be a data problem. There are none, and the
    'pending' rule (settles_on after as_of) therefore covers every blank count."""
    c = {SETTLED: 0, PENDING: 0, OVERDUE: 0}
    for cid, req in store.requests.items():
        for s in store.scopes_for(cid):
            for dv in store.deliveries_in(s.scope_id):
                for ev in {r.event for r in store.visible_outcomes(dv.delivery_id, req.as_of)}:
                    c[store.outcome(dv.delivery_id, ev, req.as_of).status] += 1
                for m in {r.metric for r in store.visible_secondaries(dv.delivery_id, req.as_of)}:
                    c[store.secondary(dv.delivery_id, m, req.as_of).status] += 1
    assert c[OVERDUE] == 0 and c[PENDING] > 0 and c[SETTLED] > 0


def test_missing_report_is_absent(store):
    req = next(iter(store.requests.values()))
    dv = store.deliveries_in(store.scopes_for(req.case_id)[0].scope_id)[0]
    assert store.outcome(dv.delivery_id, "no_such_event", req.as_of).status == ABSENT


def test_limits_dated_after_as_of_are_hidden(store):
    hidden = shown = 0
    for cid, req in store.requests.items():
        for s in store.scopes_for(cid):
            for ad in {x.ad_id for x in store.all_limits(s.scope_id)}:
                vis = {x.limit_id for x in store.visible_limits(s.scope_id, ad, req.as_of)}
                for lim in (x for x in store.all_limits(s.scope_id) if x.ad_id == ad):
                    expected = lim.effective_on <= req.as_of and lim.reported_on <= req.as_of
                    assert (lim.limit_id in vis) == expected, lim.limit_id
                    hidden += not expected
                    shown += expected
    assert hidden > 0 and shown > 0


def test_peer_deliveries_belong_to_peer_ads_without_a_case(store):
    peers = [dv for dv in store.deliveries.values() if store.scopes[dv.scope_id].case_id is None]
    assert peers and all(store.ads[dv.ad_id].ad_source == "peer" for dv in peers)
    assert sum(len(store.peer_deliveries(c)) for c in store.briefs) == len(peers)


def test_campaign_ads_in_a_case_belong_to_its_campaign(store):
    for cid, r in store.requests.items():
        for s in store.scopes_for(cid):
            for dv in store.deliveries_in(s.scope_id):
                assert store.ads[dv.ad_id].campaign_id == r.campaign_id


def test_dataset_is_opened_read_only():
    con = sqlite3.connect(f"file:{(DATASET_DIR / 'ads.sqlite').as_posix()}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("CREATE TABLE x (a)")
    con.close()
