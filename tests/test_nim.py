"""NIM overflow: the message conversion is lossless for the agent loop's content shape, and the pool routes and backs off."""
import json

from campaign_agent.ids import resolve as rid
from campaign_agent.model.nim import NimError, from_response, to_messages, to_tools
from campaign_agent.model.pool import RoutingBackend


def test_conversion_round_trip():
    contents = [{"role": "user", "parts": [{"text": "case facts"}]},
                {"role": "model", "parts": [{"function_call": {"name": "get_brief", "args": {}}}, {"function_call": {"name": "query_performance", "args": {"ad_id": rid("ad_{1}")}}}]},
                {"role": "user", "parts": [{"function_response": {"name": "get_brief", "response": {"about": "x"}}}, {"function_response": {"name": "query_performance", "response": {"pairs": []}}}]}]
    msgs = to_messages("sys", contents)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "tool"]
    ids = [c["id"] for c in msgs[2]["tool_calls"]]
    assert [m["tool_call_id"] for m in msgs[3:]] == ids
    assert json.loads(msgs[2]["tool_calls"][1]["function"]["arguments"]) == {"ad_id": rid("ad_{1}")}


def test_response_becomes_function_call_parts():
    body = {"choices": [{"message": {"content": None, "tool_calls": [{"function": {"name": "submit_plan", "arguments": "{\"template\": \"t\"}"}}]}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    content, tin, tout = from_response(body)
    assert content["parts"][0]["function_call"] == {"name": "submit_plan", "args": {"template": "t"}} and (tin, tout) == (12, 3)


def test_tools_keep_their_typed_parameters():
    decl = [{"name": "t", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}]
    assert to_tools(decl)[0]["function"]["parameters"]["properties"]["x"]["type"] == "integer"


def test_vendor_slash_ids_route_to_nim_and_need_their_own_key():
    rb = RoutingBackend("g", None)
    try:
        rb._for("meta/llama-3.3-70b-instruct")
    except RuntimeError as e:
        assert "nim" in str(e)
    else:
        raise AssertionError("expected a missing-key error")


def test_redo_asks_the_primary_pool_again_and_keeps_the_old_answer_when_it_cannot(tmp_path):
    from campaign_agent.config import Settings
    from campaign_agent.model.cache import ModelCache, make_key
    from campaign_agent.model.pool import ModelPool
    from campaign_agent.model.usage import UsageLedger

    class Live:
        def step(self, model, system, tools, contents):
            return {"role": "model", "parts": [{"text": "live"}]}, 1, 1

    class Dead:
        def step(self, model, system, tools, contents):
            raise NimError(400, "refused")

    cache = ModelCache(tmp_path / "c")
    key = make_key("v", "s", [], [])
    cache.put(key, {"key": key, "model": "gemma-4-31b-it", "response": {"role": "model", "parts": [{"text": "old"}]}})
    st = Settings(api_key="x", model=None, rpm=6000, daily_calls=400, offline=False)
    live = ModelPool(cache, UsageLedger(tmp_path / "u.jsonl"), st, ["m1"], backend=Live(), redo_models=["gemma-4-31b-it"])
    assert live.step("p", "v", "s", [], [])[0]["parts"][0]["text"] == "live"
    cache.put(key, {"key": key, "model": "gemma-4-31b-it", "response": {"role": "model", "parts": [{"text": "old"}]}}, overwrite=True)
    dead = ModelPool(cache, UsageLedger(tmp_path / "u2.jsonl"), st, ["m1"], backend=Dead(), redo_models=["gemma-4-31b-it"])
    assert dead.step("p", "v", "s", [], [])[0]["parts"][0]["text"] == "old"


def _lane_pool(tmp_path, backend, monkeypatch):
    import campaign_agent.model.pool as pool_mod
    from campaign_agent.config import Settings
    from campaign_agent.model.cache import ModelCache
    from campaign_agent.model.pool import ModelPool
    from campaign_agent.model.usage import UsageLedger

    monkeypatch.setattr(pool_mod.time, "sleep", lambda s: None)
    st = Settings(api_key="x", model=None, rpm=6000, daily_calls=0, offline=False)
    return ModelPool(ModelCache(tmp_path / "c"), UsageLedger(tmp_path / "u.jsonl"), st, ["p1"], backend=backend, backup=["gemma-4-31b-it", "v/first", "v/second"],
                     limits={"v/first": (6000, 100), "v/second": (6000, 100)}, backup_rpm=6000)


def test_repeated_payment_errors_stop_the_nim_lane_and_gemma_takes_over(tmp_path, monkeypatch):
    class B:
        def step(self, model, system, tools, contents):
            if "/" in model:
                raise NimError(402, "payment required")
            return {"role": "model", "parts": [{"text": "from gemma"}]}, 1, 1

    pool = _lane_pool(tmp_path, B(), monkeypatch)
    pool._last["gemma-4-31b-it"] = 1e12          # gemma used a moment ago, so the NIM lane is asked first
    content, model, _ = pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "a"}]}])
    assert model == "gemma-4-31b-it" and pool._lane_stopped
    assert "nim_lane_stopped" in pool.events_path.read_text(encoding="utf-8")


def test_repeated_failures_move_the_lane_to_the_next_nim_model(tmp_path, monkeypatch):
    class B:
        def step(self, model, system, tools, contents):
            if model == "v/first":
                raise NimError(500, "broken")
            return {"role": "model", "parts": [{"text": "ok"}]}, 1, 1

    pool = _lane_pool(tmp_path, B(), monkeypatch)
    pool.models = [m for m in pool.models if m != "gemma-4-31b-it"]
    pool.backup = ["v/first", "v/second"]
    _, model, _ = pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "b"}]}])
    assert model == "v/second" and "v/first" in pool._failed_over and not pool._lane_stopped


def test_an_empty_model_turn_still_becomes_a_valid_assistant_message():
    msgs = to_messages("sys", [{"role": "user", "parts": [{"text": "q"}]}, {"role": "model", "parts": []}])
    assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"]


def test_a_refused_request_never_counts_toward_a_failover(tmp_path, monkeypatch):
    class B:
        def step(self, model, system, tools, contents):
            if contents[0]["parts"][0]["text"] == "poison":
                raise NimError(400, "invalid request")
            return {"role": "model", "parts": [{"text": "ok"}]}, 1, 1

    pool = _lane_pool(tmp_path, B(), monkeypatch)
    pool.models = [m for m in pool.models if m != "gemma-4-31b-it"]
    pool.backup = ["v/first", "v/second"]
    for _ in range(6):
        try:
            pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "poison"}]}])
        except NimError:
            pass
        except Exception:
            pass
    assert "v/first" not in pool._failed_over


def test_vision_router_falls_back_to_the_nim_route_and_skips_a_dead_quota(monkeypatch):
    import campaign_agent.media.vision_agent as va

    calls = []

    def fake_ask(model, media_path, focus, name):
        calls.append(name)
        if name == "primary":
            raise NimError(429, "quota")
        return {"found": True, "answer": "ok", "evidence": [], "confidence": "high"}

    monkeypatch.setattr(va, "ask_vision", fake_ask)
    router = va.VisionRouter([(object(), "primary"), (object(), "nim")])
    assert router("a.mp4", "q")["answer"] == "ok" and router("a.mp4", "q")["answer"] == "ok"
    assert calls == ["primary", "nim", "nim"]          # the exhausted primary is not asked again


def test_a_rate_limited_nim_model_rests_and_the_next_one_of_the_chain_works(tmp_path, monkeypatch):
    class B:
        def step(self, model, system, tools, contents):
            if model == "v/first":
                raise NimError(429, "too many requests")
            return {"role": "model", "parts": [{"text": "ok"}]}, 1, 1

    pool = _lane_pool(tmp_path, B(), monkeypatch)
    pool.models = [m for m in pool.models if m != "gemma-4-31b-it"]
    pool.backup = ["v/first", "v/second"]
    _, model, _ = pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "c"}]}])
    assert model == "v/second" and pool._resting["v/first"] > 0 and not pool._lane_stopped and "v/first" not in pool._failed_over


def test_a_degraded_nim_deployment_rests_the_model_instead_of_burning_the_case(tmp_path, monkeypatch):
    class B:
        def step(self, model, system, tools, contents):
            if model == "v/first":
                raise NimError(400, 'Function id x: DEGRADED function cannot be invoked')
            return {"role": "model", "parts": [{"text": "ok"}]}, 1, 1

    pool = _lane_pool(tmp_path, B(), monkeypatch)
    pool.models = [m for m in pool.models if m != "gemma-4-31b-it"]
    pool.backup = ["v/first", "v/second"]
    _, model, _ = pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "d"}]}])
    assert model == "v/second" and pool._resting.get("v/first", 0) > 0
