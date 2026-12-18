"""Experiment: does the agent plan better when it is not handed the baseline? Same model for both versions, hard rules only in the variant.

  python experiments/plan_first.py                # offline: replays what is already recorded in experiments/plan_first/ (no live calls), then writes the report
  python experiments/plan_first.py --go           # allows live calls, at most --budget (default 250) for both versions together
  python experiments/plan_first.py --go --model gemini-3.5-flash-lite     # same flash-lite model for both versions (when NIM is unavailable)

Versions: `main` (agent-v8 prompt, baseline tool, all guardrails) and `plan-first` (own prompt version, no baseline tool, only hard rules enforced; the difference from
the reference is recorded, never rejected). Order: the 13 rule-number twin pairs (26 cases), then the 37 samples; for each case both versions.
Everything is written under experiments/plan_first/ (own cache, traces, rows, ledger and report); output.csv, the main traces and the main cache are never written.
The main cache is read-only here, and an answer from it is reused only if the same model gave it.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from twin_pairs import is_rule_number, twins  # noqa: E402

from campaign_agent.agent.loop import MAIN, PLAN_FIRST, CaseResult, Variant, run_case, save_trace  # noqa: E402
from campaign_agent.config import CODE_DIR, DATASET_DIR, MODEL_OUTPUTS_DIR, Settings  # noqa: E402
from campaign_agent.data.store import Store  # noqa: E402
from campaign_agent.facts import case_facts  # noqa: E402
from campaign_agent.handlers.question_rules import reference_allocation  # noqa: E402
from campaign_agent.model.cache import LayeredCache, ModelCache  # noqa: E402
from campaign_agent.model.client import QuotaExhausted  # noqa: E402
from campaign_agent.model.pool import ModelPool  # noqa: E402
from campaign_agent.model.usage import UsageLedger  # noqa: E402
from campaign_agent.render import write_csv  # noqa: E402
from campaign_agent.validate_output import validate_rows  # noqa: E402

HOME = CODE_DIR / "experiments" / "plan_first"
NIM_MODEL = "mistralai/mistral-large-4-1t-a52b"
FLASH_MODEL = "gemini-3.5-flash-lite"
VERSIONS: tuple[Variant, ...] = (MAIN, PLAN_FIRST)


def rule_twin_pairs(store: Store) -> list[tuple[str, str]]:
    return [(a, b) for a, b, x, y in twins(store) if is_rule_number(x) or is_rule_number(y)]


def case_order(store: Store) -> list[str]:
    ids = [c for pair in rule_twin_pairs(store) for c in pair]
    return list(dict.fromkeys(ids + store.sample_case_ids()))


class BudgetedPool(ModelPool):
    """A pool that stops asking the API once the experiment's live-call budget is spent (the cases left take the deterministic route)."""

    def __init__(self, *a: Any, budget: int, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.budget = budget

    def live_used(self) -> int:
        """Live calls made so far, failed ones included (they use the allowance too)."""
        return sum(1 for e in self.ledger.events() if not e.get("cached"))

    def _reserve(self) -> tuple[str, float] | None:
        with self._lock:
            spent = self.live_used() + sum(self._inflight.values())      # finished calls plus the ones in flight, so parallel workers cannot overshoot
        if spent >= self.budget:
            raise QuotaExhausted(f"the experiment budget of {self.budget} live calls is spent")
        return super()._reserve()


def choose_model(settings: Settings, wanted: str | None, go: bool) -> str:
    """The same model for both versions: NIM mistral-large-4 when it is served, otherwise one flash-lite model."""
    if wanted:
        return wanted
    if go and settings.nim_key:
        try:
            from campaign_agent.model.nim import NimToolBackend
            if NIM_MODEL in NimToolBackend(settings.nim_key).list_models():      # a free listing, not a model call
                return NIM_MODEL
        except Exception:
            pass
    return NIM_MODEL if not go else FLASH_MODEL


def build_pool(model: str, go: bool, budget: int) -> BudgetedPool:
    settings = Settings.from_env(offline=not go)
    cache = LayeredCache(ModelCache(HOME / "cache"), ModelCache(MODEL_OUTPUTS_DIR / "agent"), accept_model=model)
    limits = {model: (30.0, budget)} if "/" in model else {}
    return BudgetedPool(cache, UsageLedger(HOME / "usage.jsonl"), settings, [model], budget=budget, limits=limits,
                        daily_per_model=10 ** 6, **({"max_parallel": {model: 8}} if "/" in model else {}))


def run_all(store: Store, pool: BudgetedPool, ids: list[str], workers: int) -> dict[str, dict[str, CaseResult]]:
    results: dict[str, dict[str, CaseResult]] = {v.name: {} for v in VERSIONS}

    def one(job: tuple[Variant, str]) -> None:
        v, cid = job
        res = run_case(store, pool, cid, variant=v)
        save_trace(res, HOME / f"traces_{v.name}")
        results[v.name][cid] = res

    jobs = [(v, c) for c in ids for v in VERSIONS]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, jobs))
    return results


def routes_of(res: dict[str, CaseResult]) -> Counter:
    return Counter(r.route for r in res.values())


def sample_accuracy(res: dict[str, CaseResult], store: Store) -> tuple[int, int]:
    """Allocation and unallocated money equal to the sample answer, over the sample cases that finished by the agent route."""
    want = {r["case_id"]: r for r in csv.DictReader(open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline=""))}
    ok = n = 0
    for cid in store.sample_case_ids():
        r = res.get(cid)
        if r is None or not r.route.startswith("agent"):
            continue
        n += 1
        alloc = lambda row: sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(row["allocations_json"]))
        ok += alloc(r.row) == alloc(want[cid]) and float(r.row["unallocated_budget_usd"]) == float(want[cid]["unallocated_budget_usd"])
    return ok, n


def twin_correctness(res: dict[str, CaseResult], store: Store) -> tuple[int, int, int]:
    """(pairs where both cases equal our question-rule reference, pairs where both finished, pairs total). Judged by OUR reading of the question rules, not by the official answers."""
    good = done = 0
    pairs = rule_twin_pairs(store)
    for a, b in pairs:
        if a in res and b in res and res[a].route.startswith("agent") and res[b].route.startswith("agent"):
            done += 1
            ok = True
            for cid in (a, b):
                ref, left = reference_allocation(case_facts(store, cid))
                got = sorted((x["ad_variant_id"], x["scope"]["scope_id"], x["allocation_usd"]) for x in json.loads(res[cid].row["allocations_json"]))
                ok &= got == sorted((ad, sc, usd) for ad, sc, usd in ref)
            good += ok
    return good, done, len(pairs)


def trace_counts(version: str, ids: list[str]) -> Counter:
    c: Counter = Counter()
    for cid in ids:
        p = HOME / f"traces_{version}" / f"{cid}.json"
        if not p.exists():
            continue
        t = json.loads(p.read_text(encoding="utf-8"))
        c["live_calls"] += sum(1 for s in t["steps"] if s["kind"] == "model_turn" and not s["cached"])
        submits = [s for s in t["steps"] if s["kind"] == "submit_plan"]
        c["submits"] += len(submits)
        c["rejected_submits"] += sum(1 for s in submits if not s["ok"])
        for s in submits:
            for e in s["errors"]:
                if e[:2] in {"G1", "G2", "G3", "G4", "G5", "G6", "G7"}:
                    c["hard_rule_rejections_" + e[:2]] += 1
        checks = [s for s in t["steps"] if s["kind"] == "reference_check"]
        if t["route"].startswith("agent") and checks:
            c["agent_with_reference_check"] += 1
            c["agrees_with_baseline"] += bool(checks[-1]["agrees"])
    return c


def report(store: Store, results: dict[str, dict[str, CaseResult]], model: str, ids: list[str], live_used: int, budget: int) -> str:
    lines = ["# Plan-first experiment", "", f"Model for both versions: `{model}`. Live calls used: {live_used} of {budget}. Cases requested: {len(ids)} "
             f"({2 * len(rule_twin_pairs(store))} twin-pair cases, then the samples); a case counts only if its version finished it by the agent route.", "",
             "| Measure | main (agent-v8) | plan-first |", "|---|---|---|"]
    cols = {}
    for v in VERSIONS:
        res = results[v.name]
        rows = [r.row for r in res.values()]
        routes = routes_of(res)
        agent = routes["agent_accepted"] + routes["agent_after_retry"]
        tc = trace_counts(v.name, list(res))
        ok, n = sample_accuracy(res, store)
        good, done, total = twin_correctness(res, store)
        problems = len(validate_rows(store, rows, [r.case_id for r in res.values()])) if rows else 0
        cols[v.name] = [str(len(res)), f"{agent} / {len(res) - agent}", f"{routes['agent_accepted']} first try, {routes['agent_after_retry']} after retry", f"{ok} of {n}",
                        f"{good} of {done} finished (of {total})", str(sum(v2 for k, v2 in tc.items() if k.startswith('hard_rule_rejections'))) + " rejected submits",
                        str(problems), str(tc["live_calls"]), f"{tc['agrees_with_baseline']} of {tc['agent_with_reference_check']}"]
    names = ["Cases run", "Agent / fallback", "Accepted", "Sample answers matched (allocation and unallocated)",
             "Twin pairs where both cases equal our question-rule reading (NOT the official answers)", "Hard-rule violations attempted (G1 to G7)",
             "Hard-rule problems in the final rows (validator)", "Live model calls", "Agreement with the baseline (reported, not a failure)"]
    for i, name in enumerate(names):
        lines.append(f"| {name} | {cols['main'][i]} | {cols['plan-first'][i]} |")
    lines += ["", "The plan-first version enforces only hard rules (eligibility, caps, budget identity, secondary limit, as_of, citations, numbers, schema); style checks on the rationale, "
              "test arms and decision rules are skipped, so differences in those fields are not about planning. Twin-pair correctness uses our own reading of the question rules "
              "(`handlers/question_rules.py`), which is a cross-check, not ground truth."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="allow live model calls (without it the run only replays what is already recorded)")
    ap.add_argument("--budget", type=int, default=250)
    ap.add_argument("--model", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    store = Store(DATASET_DIR)
    settings = Settings.from_env(offline=not a.go)
    model = choose_model(settings, a.model, a.go)
    pool = build_pool(model, a.go, a.budget)
    ids = case_order(store)
    HOME.mkdir(parents=True, exist_ok=True)
    results = run_all(store, pool, ids, a.workers)
    for v in VERSIONS:
        write_csv(HOME / f"rows_{v.name}.csv", [r.row for r in results[v.name].values()])
    text = report(store, results, model, ids, pool.live_used(), a.budget)
    (HOME / "report.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
