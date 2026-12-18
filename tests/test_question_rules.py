"""The question-aware baseline against the plain baseline, and the new guardrails (creative detail, proposed test, specific change clause)."""
import pytest

from campaign_agent.agent.guardrails import ASKS_TEST, CONDITIONAL_TEST, creative_problems, followup_problems, rationale_problems, specific_change_clause
from campaign_agent.config import DATASET_DIR
from campaign_agent.data.store import Store
from campaign_agent.facts import case_facts
from campaign_agent.handlers.fallback import allocate
from campaign_agent.handlers.question_rules import apply_question_rules, worst_case
from campaign_agent.ids import resolve as rid
from campaign_agent.render import Plan
from campaign_agent.tools import Session, call_tool


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


def changed(store):
    out = []
    for cid in store.scored_ids():
        facts = case_facts(store, cid)
        r = apply_question_rules(facts)
        if r is None:
            continue
        plain = allocate(facts)
        if (sorted(r.allocations), r.unallocated) != (sorted(plain[0]), plain[1]):
            out.append((cid, facts, r, plain))
    return out


def test_question_aware_baseline_changes_some_cases_and_keeps_every_plan_valid(store):
    diffs = changed(store)
    assert 10 <= len(diffs) <= 120
    for cid, facts, r, plain in diffs:
        budget = int(facts.request.budget_usd)
        assert sum(u for _, _, u in r.allocations) + r.unallocated == budget, cid
        assert r.unallocated >= 0 and all(u > 0 for _, _, u in r.allocations), cid
        eligible = {s.scope_id for s in facts.scopes if s.eligible}
        assert all(sc in eligible for _, sc, _ in r.allocations), cid
        for ad, sc, u in r.allocations:
            pair = next(p for p in facts.pairs if p.ad_id == ad and p.scope_id == sc)
            assert pair.cap_usd is None or u <= pair.cap_usd, cid


def test_worst_case_rule_makes_the_twins_differ(store):
    by_campaign: dict[str, list] = {}
    for cid in store.scored_ids():
        wc = worst_case(store.requests[cid].question)
        if wc:
            by_campaign.setdefault(store.requests[cid].campaign_id, []).append((cid, wc))
    pairs = [v for v in by_campaign.values() if {w["meets_limit"] for _, w in v} == {True, False}]
    assert pairs, "expected a campaign with one request meeting the worst-case limit and one failing it"
    for group in pairs:
        outs = {w["meets_limit"]: apply_question_rules(case_facts(store, cid)).allocations for cid, w in group}
        assert outs[True] != outs[False]


def test_worst_case_arithmetic():
    q = "It covers a fixed 50-order cohort: 46 have been adjudicated and four are unresolved. The audit records 2 errors among the 46 adjudicated orders. Require the worst-case rate to be at or below the 10% limit"
    wc = worst_case(q)
    assert wc["worst_case_rate_pct"] == 12.0 and wc["best_case_rate_pct"] == 4.0 and not wc["meets_limit"] and wc["tolerable_additional"] == 3


def test_generic_change_clauses_are_rejected():
    assert not specific_change_clause(rid("Use ad_{9} in Riverton. If failure rate rises, this changes."))
    assert not specific_change_clause(rid("Use ad_{9} in Riverton at $4 per order. If ad_{9}'s return rate rises above 10%, ad_{9} remains best."))
    assert specific_change_clause(rid("Use ad_{9} in Riverton at $4 per order. If its return rate rises above 10%, move the budget to ad_{7}."))


def test_raw_scope_ids_in_a_rationale_are_rejected(store):
    cid = next(iter(store.scored_ids()))
    s = Session(store, case_facts(store, cid))
    plan = Plan(template="t", rationale=rid("Use ad_{9} in scope_{12} at $4 per order. If its return rate rises above 10%, move the budget to ad_{7} in Riverton, as before."))
    assert any("region label" in e for e in rationale_problems(s, plan))


def test_creative_detail_must_come_from_inspect_creative(store):
    cid = next(c for c in store.scored_ids() if case_facts(store, c).pairs)
    facts = case_facts(store, cid)
    s = Session(store, facts)
    ad = facts.pairs[0].ad_id
    plan = Plan(template="t", creative=[{"ad_variant_id": ad, "element": "opener", "proposed_change": "Show the product close-up", "reference": "0:03"}])
    assert any("inspect_creative" in e for e in creative_problems(s, plan))      # never looked at the creative
    s.media.append((ad, '{"video_segments": [{"start_ms": 0, "end_ms": 3000}], "media_description_data": "close-up at 0:03"}'))
    assert creative_problems(s, plan) == []
    plan.creative[0]["reference"] = "0:42"
    assert any("0:42" not in e and "42s" in e for e in creative_problems(s, plan))


def test_a_question_that_asks_for_a_test_needs_a_proposed_comparison(store):
    asking = [c for c in store.scored_ids() if ASKS_TEST.search(store.requests[c].question) and not CONDITIONAL_TEST.search(store.requests[c].question)]
    assert asking and len(asking) < len(store.scored_ids())
    s = Session(store, case_facts(store, asking[0]))
    assert followup_problems(s, Plan(template="t"))
    ok = Plan(template="t", comparisons=[{"status": "proposed", "decision_rule": "Adopt it if the new arm costs less per outcome."}])
    assert followup_problems(s, ok) == []


def test_question_names_its_own_result_date():
    from campaign_agent.freetext.result_date import question_result_date
    q = "Price the test and say whether both arms can report by January 31."
    assert question_result_date(q, "2026-01-27") == "2026-01-31"
    assert question_result_date("No date is named here.", "2026-01-27") is None
    assert question_result_date("Both arms must report by January 5.", "2026-12-20") == "2027-01-05"


def test_test_fit_uses_the_date_the_question_names_and_the_quoted_price(store):
    import re

    from campaign_agent.agent.guardrails import parse_plan
    from campaign_agent.freetext.result_date import question_result_date
    cid = next(c for c in store.scored_ids() if question_result_date(store.requests[c].question, store.requests[c].as_of))
    s = Session(store, case_facts(store, cid))
    named = question_result_date(s.req.question, s.req.as_of)
    from campaign_agent.agent.guardrails import _quote_text
    price = float(re.findall(r"\$(\d+(?:\.\d+)?)", _quote_text(s))[0])
    for result, expect in ((named, True), (str(int(named[:4]) + 1) + named[4:], False)):
        s.cost_calls.append({"estimated_cost_usd": 2 * price, "arms": 2, "price_per_arm_usd": price, "setup_fee_usd": 0.0, "result_date": result,
                             "decision_deadline": s.req.decision_deadline, "fits_deadline": result <= s.req.decision_deadline, "test_cost_ref": len(s.cost_calls)})
        plan, _ = parse_plan(s, {"comparisons": [{"status": "proposed", "arms": ["Current copy", "Copy with the check"], "varied": ["copy"], "held_fixed": ["audience"],
                                                   "decision_rule": "Switch if cost drops.", "test_cost_ref": len(s.cost_calls) - 1}]})
        c = plan.comparisons[-1]
        assert c["estimated_cost_usd"] == 2 * price and c["fits_deadline"] is expect


def test_invented_arm_ids_are_rejected_and_plain_names_pass(store):
    from campaign_agent.agent.guardrails import proposed_test_problems
    cid = next(iter(store.scored_ids()))
    s = Session(store, case_facts(store, cid))
    bad = Plan(template="t", comparisons=[{"status": "proposed", "arms": ["ad_46_original", "ad_46_revised"], "decision_rule": "x"}])
    good = Plan(template="t", comparisons=[{"status": "proposed", "arms": [rid("Current ad_{46} copy"), rid("ad_{46} with the revised opening")], "decision_rule": "x", "estimated_cost_usd": 10}])
    assert any("two short arm names" in e for e in proposed_test_problems(s, bad))
    assert not any("two short arm names" in e for e in proposed_test_problems(s, good))


def test_contribution_ranking_uses_projected_total_not_unit_price(store):
    pairs = []
    for cid in store.scored_ids():
        f = case_facts(store, cid)
        r = apply_question_rules(f)
        if r and "projected_contribution_for_one_block" in r.notes:
            top = r.notes["projected_contribution_for_one_block"]
            assert top == sorted(top, key=lambda x: -x["total_contribution_usd"])
            assert r.allocations[0][0] == top[0]["ad_id"]
            pairs.append((cid, top))
    assert len(pairs) >= 6
    # a lower price per unit can still lead when it buys more units: find such a case
    assert any(top[0]["contribution_per_unit_usd"] < max(x["contribution_per_unit_usd"] for x in top) for _, top in pairs)


def test_deviation_that_argues_only_the_unit_price_is_rejected(store):
    from campaign_agent.agent.guardrails import _argues_totals
    assert not _argues_totals(rid("ad_{11} pays $25 per unit, more than ad_{09}'s $22, so it should lead"), [])
    assert _argues_totals(rid("ad_{09} exceeds its service limit in this market"), [])


def test_a_deadline_sentence_is_not_a_decision_rule(store):
    from campaign_agent.agent.guardrails import decision_rule_problems
    cid = next(iter(store.scored_ids()))
    s = Session(store, case_facts(store, cid))
    lim = f"{s.req.secondary_limit_pct:g}"
    assert decision_rule_problems(s, {"decision_rule": "The test cannot be funded because the result date (2026-02-01) exceeds the decision deadline (2026-01-30)."})
    assert decision_rule_problems(s, {"decision_rule": "Switch to B if it is better."})
    good = f"Switch to the edited arm if it lowers cost per fulfilled order and the rate stays at or below {lim}% after both arms settle."
    assert decision_rule_problems(s, {"decision_rule": good}) == []


@pytest.mark.skip(reason="needs the recorded media descriptions (model_outputs/media), which are not included in this repo")
def test_a_failed_focused_vision_call_returns_the_general_description_and_marks_the_case(store):
    cid = next(c for c in store.scored_ids() if case_facts(store, c).pairs)
    facts = case_facts(store, cid)
    ad = next(p.ad_id for p in facts.pairs if store.ads[p.ad_id].media_path)

    def broken(media_path, focus):
        raise RuntimeError("quota")

    s = Session(store, facts, vision=broken)
    res = call_tool(s, "inspect_creative", {"ad_id": ad, "focus": "what is shown first?"})
    assert "vision_error" not in res and "GENERAL description" in res["vision_note"] and res["media_description_data"]
    assert s.vision_failures == [ad] and any(x["kind"] == "vision_fallback" for x in s.trace)


def test_redo_queue_puts_vision_failures_right_after_fallbacks():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from redo_queue import queue
    text = (rid("\n## case_{1}: WARN\nevidence WARN | route agent_accepted\n- [decision] a\n- [decision] b\n"
            "\n## case_{2}: WARN\nevidence WARN | route agent_accepted\n- [evidence] focused vision call failed for ad_{1}: x\n"
            "\n## case_{3}: WARN\nevidence WARN | route fallback_quota\n- [evidence] route fallback_quota\n"
            "\n## case_{4}: FAIL\nevidence FAIL | route agent_accepted\n- [evidence] x\n\n## case_{5}: PASS\nevidence PASS | route agent_accepted\n- all three checks passed\n"))
    assert queue(text) == [rid("case_{3}"), rid("case_{4}"), rid("case_{2}"), rid("case_{1}")]      # fallbacks first, then the other FAILs, vision failures, WARNs


def test_underfunding_rule_rejects_holding_money_the_reference_funds(store):
    """G11: a plan that leaves more unallocated than the reference needs a quoted rule; a claimed 'remaining cap' below the effective cap is rejected outright."""
    from campaign_agent.agent import guardrails
    from campaign_agent.facts import case_facts
    from campaign_agent.handlers.question_rules import reference_allocation
    from campaign_agent.tools import Session
    for cid in store.scored_ids():        # a case where the reference puts the whole budget on one ad in one scope
        facts = case_facts(store, cid)
        ref, left = reference_allocation(facts)
        if len(ref) == 1 and left == 0 and ref[0][2] >= 10:
            break
    else:
        raise AssertionError("no case where the reference funds one ad with the whole budget")
    s = Session(store, facts)
    ad, sc, usd = ref[0]
    part = usd // 5
    plan = type("P", (), {"unallocated_usd": usd - part, "allocations": [(ad, sc, part)], "rationale": "Fund it for the remaining scope cap."})()
    errs = guardrails.underfunding_problems(s, plan, {"deviation_reason": "x", "deviation_quote": "y"})
    assert errs and errs[0].startswith("G11") and guardrails.classify_error(errs[0]) == "hard"
    full = type("P", (), {"unallocated_usd": 0, "allocations": [(ad, sc, usd)], "rationale": "ok"})()
    assert guardrails.underfunding_problems(s, full, {}) == []
