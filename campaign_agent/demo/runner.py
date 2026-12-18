"""`python main.py --demo`: run the real agent loop, tools, guardrails, renderer and validator on a made-up mini dataset with made-up recorded model answers.

No dataset, no network and no API key are used. The "model" is a replay of `recordings.json`: it answers each turn with the next recorded
list of function calls, exactly where a live model would call its tools. Everything else (data layer, as_of visibility, tools, guardrails,
retry logic, row rendering, validation) is the same code a live run uses.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from ..agent.loop import CaseResult, run_case
from ..config import Settings
from ..data.store import Store
from ..ids import resolve
from ..model.cache import ModelCache
from ..model.pool import ModelPool
from ..model.usage import UsageLedger
from ..render import write_csv
from ..validate_output import validate_rows
from .dataset import build_demo_dataset

RECORDINGS = Path(__file__).with_name("recordings.json")


class RecordedBackend:
    """Replays recorded turns. The case is read from the first user message; the turn is the number of model turns already in the conversation."""

    def __init__(self, recordings: dict[str, list[list[list]]]) -> None:
        self.recordings = recordings

    def step(self, model: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, int, int]:
        first = contents[0]["parts"][0]["text"]
        case_id = json.loads(first[first.index("{"):])["case"]["case_id"]
        turn = sum(1 for c in contents if c.get("role") == "model")
        turns = self.recordings[case_id]
        calls = turns[min(turn, len(turns) - 1)]
        return {"role": "model", "parts": [{"function_call": {"name": n, "args": a}} for n, a in calls]}, 0, 0


def _short(value: object, limit: int = 100) -> str:
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[: limit - 3] + "..."


def narrate(store: Store, res: CaseResult) -> list[str]:
    """The story of one case: question, every model turn and tool call, every guardrail verdict, the plan."""
    req = store.requests[res.case_id]
    out = [f"=== {res.case_id}: {req.question}", f"    budget ${req.budget_usd:g}, evidence cutoff {req.as_of}, objective {req.objective}, secondary {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct:g}%"]
    for step in res.trace["steps"]:
        kind = step["kind"]
        if kind == "model_turn":
            out.append(f"  model turn {step['turn']} calls: {', '.join(step['calls'])}")
        elif kind == "tool_call" and step["by"] == "model":
            out.append(f"    tool {step['tool']}({_short(step['args'], 60)[1:-1] if step['args'] else ''})" + (f" -> {step['rows']} rows" if step["rows"] else "") + (f" ERROR {step['error']}" if step["error"] else ""))
        elif kind == "submit_plan":
            if step["ok"]:
                out.append(f"    submit_plan attempt {step['attempt']}: PASSED all guardrails")
            else:
                out.append(f"    submit_plan attempt {step['attempt']}: REJECTED")
                out += [f"      - {e[:150]}" for e in step["errors"]]
        elif kind == "fallback":
            out.append(f"    fallback: {step['why']}")
    row = res.row
    allocs = json.loads(row["allocations_json"])
    out.append(f"  route: {res.route} after {res.turns} model turns")
    out.append("  plan: " + ("; ".join(f"{a['ad_variant_id']} in {a['scope']['scope_id']} ${a['allocation_usd']:g}" for a in allocs) if allocs else "hold the spend") + f"; unallocated ${float(row['unallocated_budget_usd']):g}")
    for c in json.loads(row["comparisons_json"]):
        out.append(f"  comparison ({c.get('status')}): {_short(c.get('arms'), 90)} - {c.get('finding') or c.get('decision_rule') or ''}"[:260])
    out.append(f"  rationale: {row['rationale']}")
    return out


def run_demo(out_csv: Path | None = None, quiet: bool = False) -> tuple[list[CaseResult], list[str]]:
    """Run the three demo cases. Returns the results and the validator's problem list (empty when the output file is valid)."""
    recordings = {k: v for k, v in resolve(json.loads(RECORDINGS.read_text(encoding="utf-8"))).items() if not k.startswith("_")}
    with tempfile.TemporaryDirectory(prefix="campaign-demo-") as tmp:
        root = Path(tmp)
        store = Store(build_demo_dataset(root / "dataset"))
        settings = Settings(api_key=None, model="recorded-demo-model", rpm=6000, daily_calls=10 ** 6, offline=False)
        pool = ModelPool(ModelCache(root / "cache"), UsageLedger(root / "usage.jsonl"), settings, ["recorded-demo-model"], backend=RecordedBackend(recordings))
        ids = store.scored_ids()
        results = [run_case(store, pool, cid) for cid in ids]
        rows = [r.row for r in results]
        problems = validate_rows(store, rows, ids)
        if out_csv is not None:
            write_csv(out_csv, rows)
        if not quiet:
            print("DEMO: made-up data, recorded made-up model answers, real agent loop and guardrails. No dataset, no network, no API key.\n")
            for r in results:
                print("\n".join(narrate(store, r)) + "\n")
            print(f"validator: {len(problems)} problems" + ("" if not problems else "\n" + "\n".join(map(str, problems))))
            if out_csv is not None:
                print(f"wrote {len(rows)} rows to {out_csv}")
    return results, [str(p) for p in problems]
