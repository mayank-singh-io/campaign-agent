"""P2: the agent loop with a scripted backend. No live calls."""
import pytest

from campaign_agent.agent.loop import run_case
from campaign_agent.config import DATASET_DIR, Settings
from campaign_agent.data.store import Store
from campaign_agent.facts import case_facts
from campaign_agent.handlers.fallback import allocate, fallback_plan
from campaign_agent.model.cache import ModelCache
from campaign_agent.model.pool import ModelPool
from campaign_agent.model.usage import UsageLedger
from campaign_agent.validate_output import validate_rows


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


class Scripted:
    """Returns the next scripted model content per step (the last one repeats)."""

    def __init__(self, script):
        self.script, self.n = script, 0

    def step(self, model, system, tools, contents):
        item = self.script[min(self.n, len(self.script) - 1)]
        self.n += 1
        return item, 10, 5


TOOLS_TURN = {"role": "model", "parts": [{"function_call": {"name": n, "args": {}}} for n in
                                          ("get_brief", "get_scopes_and_caps", "query_performance", "get_limit_notes", "get_baseline_plan")]}


def pool_for(tmp_path, script, offline=False):
    script = [TOOLS_TURN] + script          # the model must fetch the facts itself before submitting
    st = Settings(api_key="x", model=None, rpm=6000, daily_calls=400, offline=offline)
    return ModelPool(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), st, ["m1", "m2"], backend=Scripted(script))


import re

from campaign_agent.agent.guardrails import ASKS_TEST, PRICED  # noqa: E402
from campaign_agent.agent.loop import MAX_TURNS


def call(name, **args):
    return {"role": "model", "parts": [{"function_call": {"name": name, "args": args}}]}


def good_plan(store, cid):
    facts = case_facts(store, cid)
    allocs, left = allocate(facts)
    plan = fallback_plan(store, facts)
    out = {"template": "t", "allocations": [{"ad_id": a, "scope_id": s, "allocation_usd": u} for a, s, u in allocs],
           "unallocated_usd": left, "rationale": plan.rationale}
    if ASKS_TEST.search(facts.request.question):      # a question that asks for a test needs a proposed comparison with a decision rule
        out["comparisons"] = [{"status": "proposed", "arms": ["Current copy", "Copy with the edit"], "varied": ["opener"], "held_fixed": ["audience"], "decision_rule": f"Switch to the edited arm if it lowers cost per outcome and the {facts.request.secondary_limit_pct:g}% limit still holds."}]
    return out


def over_cap(plan):
    first = dict(plan["allocations"][0], allocation_usd=plan["allocations"][0]["allocation_usd"] + 100000)
    return dict(plan, allocations=[first] + plan["allocations"][1:])


def first_case(store):
    for cid in store.sample_case_ids():
        if allocate(case_facts(store, cid))[0] and not PRICED.search(store.requests[cid].question):
            return cid


def test_submit_without_fetching_facts_is_refused(store, tmp_path):
    cid = first_case(store)
    st = Settings(api_key="x", model=None, rpm=6000, daily_calls=400, offline=False)
    p = ModelPool(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), st, ["m1"], backend=Scripted([call("submit_plan", **good_plan(store, cid)), TOOLS_TURN, call("submit_plan", **good_plan(store, cid))]))
    r = run_case(store, p, cid)
    first = [x for x in r.trace["steps"] if x["kind"] == "submit_plan"][0]
    assert first["errors"][0].startswith("G0") and r.route == "agent_after_retry"
    assert [x["tool"] for x in r.trace["steps"] if x["kind"] == "tool_call"][0] == "get_case"


def test_accepted_on_first_submit(store, tmp_path):
    cid = first_case(store)
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **good_plan(store, cid))]), cid)
    assert r.route == "agent_accepted" and r.turns == 2
    assert validate_rows(store, [r.row], [cid]) == []


def test_retry_after_guardrail_error_then_accept(store, tmp_path):
    cid = first_case(store)
    bad = over_cap(good_plan(store, cid))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **bad), call("submit_plan", **good_plan(store, cid))]), cid)
    assert r.route == "agent_after_retry" and r.turns == 3
    errs = [x for x in r.trace["steps"] if x["kind"] == "submit_plan"][0]["errors"]
    assert any(e.startswith("G3") for e in errs)


def test_three_failures_fall_back_to_the_handler(store, tmp_path):
    cid = first_case(store)
    bad = over_cap(good_plan(store, cid))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **bad)]), cid)
    assert r.route == "fallback_guardrail" and validate_rows(store, [r.row], [cid]) == []


def test_max_turns_when_the_model_never_submits(store, tmp_path):
    cid = first_case(store)
    r = run_case(store, pool_for(tmp_path, [call("get_brief")]), cid)
    assert r.route == "fallback_max_turns" and r.turns == MAX_TURNS and validate_rows(store, [r.row], [cid]) == []


def test_unknown_tool_and_text_only_answers_do_not_crash(store, tmp_path):
    cid = first_case(store)
    script = [call("drop_tables"), {"role": "model", "parts": [{"text": "no tool"}]}, call("submit_plan", **good_plan(store, cid))]
    r = run_case(store, pool_for(tmp_path, script), cid)
    assert r.route == "agent_accepted"


def test_funding_a_failing_ad_is_rejected(store, tmp_path):
    cid = first_case(store)
    f = case_facts(store, cid)
    bad = next(p for p in f.pairs if p.scope.eligible and not p.passes)
    plan = dict(good_plan(store, cid))
    plan["allocations"] = [{"ad_id": bad.ad_id, "scope_id": bad.scope_id, "allocation_usd": 5}]
    plan["unallocated_usd"] = int(f.request.budget_usd) - 5
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **plan)]), cid)
    assert r.route == "fallback_guardrail"
    errs = [x for x in r.trace["steps"] if x["kind"] == "submit_plan"][0]["errors"]
    assert any(e.startswith(("G1", "G2", "G3", "G5")) for e in errs)


def test_numbers_in_text_must_come_from_tools(store, tmp_path):
    cid = first_case(store)
    ok = good_plan(store, cid)
    bad = dict(ok, rationale=re.sub(r"\$[\d.]+", "$987654", ok["rationale"], count=1))
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **bad), call("submit_plan", **ok)]), cid)
    errs = [x for x in r.trace["steps"] if x["kind"] == "submit_plan"][0]["errors"]
    assert any(e.startswith("G7") for e in errs) and r.route == "agent_after_retry"


def test_offline_cache_miss_is_a_quota_fallback_and_cache_replays(store, tmp_path):
    cid = first_case(store)
    r = run_case(store, pool_for(tmp_path, [call("submit_plan", **good_plan(store, cid))], offline=True), cid)
    assert r.route == "fallback_quota"
    p = pool_for(tmp_path / "w", [call("submit_plan", **good_plan(store, cid))])
    run_case(store, p, cid)
    again = ModelPool(p.cache, p.ledger, Settings("x", None, 6000, 400, True), ["m1"], backend=Scripted([]))
    r3 = run_case(store, again, cid)
    assert r3.route == "agent_accepted" and r3.cached_turns == 2


def test_a_turn_that_only_repeats_answered_calls_is_told_to_submit(store, tmp_path):
    cid = first_case(store)
    r = run_case(store, pool_for(tmp_path, [call("get_brief"), call("get_brief"), call("submit_plan", **good_plan(store, cid))]), cid)
    tools = [x for x in r.trace["steps"] if x["kind"] == "tool_call" and x["tool"] == "get_brief"]
    assert len(tools) == 1                      # the repeat was not run again
