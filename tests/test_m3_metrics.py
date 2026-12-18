"""M3: the metrics kernel, checked against the sample outputs."""
import csv
import json
import sys
from decimal import Decimal

import pytest

from campaign_agent.config import CODE_DIR, DATASET_DIR
from campaign_agent.data.models import Request
from campaign_agent.data.store import Store
from campaign_agent.ids import resolve as rid
from campaign_agent.metrics import ad_scope_metrics, case_metrics, meets, primary_value, rate_pct, stressed_rate

sys.path.insert(0, str(CODE_DIR / "scripts"))
from compare_metrics import compare  # noqa: E402


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


@pytest.fixture(scope="module")
def sample_rows():
    with (DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def _req(**kw):
    base = dict(case_id="c", campaign_id=rid("campaign_{1}"), question="", as_of="2026-01-01", decision_deadline="2026-01-03", budget_usd=100.0,
                objective="cost_per_outcome", success_event="e", outcome_value_usd=None, incentive_cost_usd=None,
                secondary_metric="m", secondary_operator="<=", secondary_limit_pct=10.0)
    return Request(**{**base, **kw})


def test_every_sample_case_has_exactly_its_metric_rows(store, sample_rows):
    """For each sample case: the same set of (ad, scope) pairs, and the same spend, outcomes, primary and secondary values as the sample answer."""
    pending_seen = 0
    for cid, row in sample_rows.items():
        rows = json.loads(row["decision_metrics_json"])
        got = {(m.ad_id, m.scope_id): m for m in case_metrics(store, cid)}
        assert len(got) == len(rows), cid
        for obj in rows:
            m = got[(obj["ad_variant_id"], obj["scope"]["scope_id"])]
            if "spend_usd" in obj:
                assert float(m.spend_usd) == obj["spend_usd"], cid
            if "qualifying_outcomes" in obj:
                assert m.outcomes == obj["qualifying_outcomes"], cid
            prim = obj["primary"]
            assert (m.primary.value, m.primary.status) == (None if prim["value"] is None else Decimal(repr(prim["value"])), prim["status"]), cid
            sec = obj["secondary"]
            assert m.secondary.status == sec["status"] and m.secondary.meets_limit == sec["meets_limit"], cid
            assert m.secondary.value == (None if sec["value"] is None else Decimal(repr(sec["value"]))), cid
            if sec["status"] == "pending":
                pending_seen += 1
                assert m.secondary.value is None and m.secondary.meets_limit is None and m.pending_until
    assert pending_seen > 0


def test_every_sample_metric_object_matches(store, sample_rows):
    stats, bad = compare(store, sample_rows)
    assert stats[("objects", True)] == sum(len(json.loads(r["decision_metrics_json"])) for r in sample_rows.values())
    assert bad == []


def test_rounding_follows_python_round_not_half_up():
    assert rate_pct(1, 8) == Decimal("12.5")
    assert rate_pct(25, 800) == Decimal("3.12")          # 3.125 exactly: the samples print 3.12
    assert primary_value(_req(), Decimal(82), 16)[0] == Decimal("5.12")   # 5.125 -> 5.12
    assert primary_value(_req(), Decimal(79), 8)[0] == Decimal("9.88")    # 9.875 -> 9.88
    assert primary_value(_req(), Decimal(64), 19)[0] == Decimal("3.37")


def test_objectives():
    assert primary_value(_req(objective="max_confirmed_outcomes"), Decimal(64), 17) == (Decimal(17), "count")
    assert primary_value(_req(objective="net_value", outcome_value_usd=26.0), Decimal(58), 19) == (Decimal("436.00"), "USD")
    assert primary_value(_req(objective="net_value", outcome_value_usd=26.0, incentive_cost_usd=2.0), Decimal(58), 19)[0] == Decimal("398.00")
    assert primary_value(_req(), Decimal(10), 0)[0] is None       # nothing to divide by


def test_zero_denominator_and_stress():
    assert rate_pct(0, 0) is None
    assert rate_pct(0, 48) == Decimal("0.0")
    assert stressed_rate(1, 16, 1) == Decimal("12.5")             # one more return in 16 -> 12.50%
    assert stressed_rate(1, 21, 1) == Decimal("9.52")             # a second substitution in 21 reviews


def test_limit_operators_include_equality():
    assert meets(Decimal("6"), "<=", Decimal("6.0")) and meets(Decimal("6"), ">=", Decimal("6"))
    assert not meets(Decimal("6.01"), "<=", Decimal("6")) and not meets(Decimal("5.99"), ">=", Decimal("6"))


def test_two_deliveries_of_one_ad_are_pooled(store):
    pooled = [(cid, sc.scope_id, ad) for cid in store.scored_ids() for sc in store.scopes_for(cid)
              for ad in {d.ad_id for d in store.deliveries_in(sc.scope_id)}
              if len([d for d in store.deliveries_in(sc.scope_id) if d.ad_id == ad]) > 1]
    assert pooled
    for cid, sid, ad in pooled:
        m = ad_scope_metrics(store, store.requests[cid], sid, ad)
        ds = [d for d in store.deliveries_in(sid) if d.ad_id == ad]
        assert len(m.delivery_ids) == len(ds) > 1 and m.spend_usd == sum(Decimal(repr(d.spend_usd)) for d in ds)


def test_pending_outcome_gives_null_primary(store):
    pend = [m for cid in store.requests for m in case_metrics(store, cid) if m.outcome_status == "pending"]
    assert pend and all(m.primary.value is None and m.primary.status == "pending" and m.outcomes is None for m in pend)


def test_kernel_never_raises_on_any_case(store):
    n = 0
    for cid in store.requests:
        for m in case_metrics(store, cid, eligible_only=False):
            n += 1
            assert m.primary.status in {"confirmed", "pending", "partial_window", "unavailable"}
            assert m.secondary.status in {"confirmed", "pending", "partial_window", "unavailable"}
            assert (m.secondary.meets_limit is None) or m.secondary.status == "confirmed"
    assert n > 2000
