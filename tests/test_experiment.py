"""The plan-first experiment stays inside its budget and its own folder."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from plan_first import BudgetedPool  # noqa: E402

from campaign_agent.config import Settings  # noqa: E402
from campaign_agent.model.cache import LayeredCache, ModelCache  # noqa: E402
from campaign_agent.model.client import QuotaExhausted  # noqa: E402
from campaign_agent.model.usage import UsageLedger  # noqa: E402


class Live:
    def step(self, model, system, tools, contents):
        return {"role": "model", "parts": [{"text": "x"}]}, 1, 1


def test_budget_stops_live_calls_and_only_the_experiment_folder_is_written(tmp_path):
    own, main = ModelCache(tmp_path / "own"), ModelCache(tmp_path / "main")
    st = Settings(api_key="k", model=None, rpm=6000, daily_calls=10 ** 6, offline=False)
    pool = BudgetedPool(LayeredCache(own, main, accept_model="m1"), UsageLedger(tmp_path / "u.jsonl"), st, ["m1"], backend=Live(), budget=2)
    for i in range(2):
        pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": str(i)}]}])
    with pytest.raises(QuotaExhausted):
        pool.step("p", "v", "s", [], [{"role": "user", "parts": [{"text": "third"}]}])
    assert len(own) == 2 and len(main) == 0


def test_main_cache_answers_are_reused_only_from_the_same_model(tmp_path):
    own, main = ModelCache(tmp_path / "own"), ModelCache(tmp_path / "main")
    main.put("a" * 64, {"model": "m1", "response": 1})
    main.put("b" * 64, {"model": "other", "response": 2})
    layered = LayeredCache(own, main, accept_model="m1")
    assert layered.get("a" * 64)["response"] == 1 and layered.get("b" * 64) is None
