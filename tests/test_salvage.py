"""Hard and soft guardrails, salvage of the model's last plan, and the route labels (scripted model, no live calls)."""
import re

from test_p2_agent import call, first_case, good_plan, over_cap, pool_for, store  # noqa: F401  (store is a fixture)

from campaign_agent.agent.guardrails import classify_error, repair_form
from campaign_agent.agent.loop import AGENT_ROUTES, run_case
from campaign_agent.facts import case_facts
from campaign_agent.ids import resolve as rid
from campaign_agent.render import label
from campaign_agent.tools import Session
from campaign_agent.validate_output import validate_rows


def too_long(plan):
    return dict(plan, rationale=plan["rationale"] + " " + "The decision follows the confirmed records and the secondary limit stays met. " * 4)


def with_scope_id(store, cid, plan):
    scope = plan["allocations"][0]["scope_id"]
    return dict(plan, rationale=plan["rationale"].replace(plan["rationale"].split(".")[0], f"Fund the placement {scope}", 1))


def test_error_classes_follow_the_official_contract():
    assert classify_error(rid("G3 ad_{1}/scope_{1} gets $200, cap is $100")) == "hard"
    assert classify_error("G7 these numbers in your text do not appear in any tool result: 9") == "hard"
    assert classify_error("G8 price_per_arm_usd 50 does not appear in the question, brief or limit notes; price the test") == "hard"
    assert classify_error("G10 rationale must be 127 to 256 characters, it has 301") == "wording"
    assert classify_error("G10 the change clause is too generic: x") == "clause"
    assert classify_error("G10 name markets by their region label (as get_scopes_and_caps shows it") == "form"
    assert classify_error("G8 the question asks you to propose a test: add a comparison") == "missing"
    assert classify_error("G8 the decision_rule of a proposed test must be a real switching rule; it lacks: the secondary limit (10%) that must still hold") == "missing"
    assert classify_error("G8 the decision_rule of a proposed test must be a real switching rule; it lacks: which arm wins (say 'switch to ...')") == "wording"


def test_a_plan_that_only_fails_soft_rules_is_accepted_with_warnings_and_unchanged(store, tmp_path):
    cid = first_case(store)
    plan = too_long(good_plan(store, cid))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **plan)]), cid)
    assert r.route == "agent_accepted_with_warnings" and r.route in AGENT_ROUTES
    assert r.trace["repairs"] == [] and r.trace["soft_warnings"]
    assert r.row["rationale"] == plan["rationale"].strip()                      # Python wrote nothing
    assert json_allocs(r.row) == [(a["ad_id"], a["scope_id"], a["allocation_usd"]) for a in plan["allocations"]]
    assert validate_rows(store, [r.row], [cid]) == []


def json_allocs(row):
    import json
    return [(a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(row["allocations_json"])]


def test_scope_ids_in_the_rationale_are_replaced_by_region_labels_and_nothing_else_changes(store, tmp_path):
    cid = first_case(store)
    base = good_plan(store, cid)
    plan = with_scope_id(store, cid, base)
    assert re.search(r"scope_\d+", plan["rationale"])
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **plan)]), cid)
    assert r.route == "agent_repaired" and not re.search(r"scope_\d+", r.row["rationale"])
    assert r.trace["repairs"][0]["field"] == "rationale" and json_allocs(r.row) == [(a["ad_id"], a["scope_id"], a["allocation_usd"]) for a in base["allocations"]]
    facts = case_facts(store, cid)
    assert label(next(sc for sc in facts.scopes if sc.scope_id == base["allocations"][0]["scope_id"])) in r.row["rationale"]


def test_the_same_hard_error_twice_goes_straight_to_the_fallback(store, tmp_path):
    cid = first_case(store)
    bad = over_cap(good_plan(store, cid))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **bad)]), cid)
    assert r.route == "fallback_guardrail" and "twice" in r.trace["why"]
    assert len([x for x in r.trace["steps"] if x["kind"] == "submit_plan"]) == 2


def test_a_hard_error_is_never_salvaged_even_with_soft_errors(store, tmp_path):
    cid = first_case(store)
    plan = too_long(over_cap(good_plan(store, cid)))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **plan)]), cid)
    assert r.route == "fallback_guardrail" and r.trace["repairs"] == []


def test_repair_form_replaces_only_names(store):
    cid = first_case(store)
    s = Session(store, case_facts(store, cid))
    args = {"rationale": rid("Use ad_{1} in scope_{1234} at $5."), "allocations": [{"ad_id": rid("ad_{1}"), "scope_id": rid("scope_{1234}"), "allocation_usd": 5}],
            "comparisons": [{"status": "proposed", "arms": ["ad_46_original", "ad_46_revised"], "varied": ["opener"]}]}
    fixed, repairs = repair_form(s, args)
    assert fixed["allocations"] == args["allocations"] and fixed["comparisons"][0]["arms"] == ["Current version", "Edited version"]
    assert {r["field"] for r in repairs} >= {"comparisons[0].arms"}


def test_a_runaway_rationale_is_a_hard_error_and_never_salvaged(store, tmp_path):
    cid = first_case(store)
    plan = dict(good_plan(store, cid))
    plan["rationale"] = plan["rationale"] + " " + "Another sentence that only repeats the decision and the limit. " * 12
    assert len(plan["rationale"]) > 600
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **plan)]), cid)
    assert r.route == "fallback_guardrail" and r.trace["repairs"] == []
