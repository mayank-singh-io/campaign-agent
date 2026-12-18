"""Run the campaign agent. Examples (from the project root):

  python main.py                                 the full run: agent mode, writes output.csv (no key: replays model_outputs/ if you have recordings, else the deterministic fallback)
  python main.py --mode fallback                 deterministic handler for every scored case (always valid, no API calls)
  python main.py --mode agent --cases ID1,ID2    Gemini agent for the listed cases, fallback where the agent cannot answer
  python main.py --demo                          offline demo on made-up data: agent loop, guardrails and output, no dataset or key needed
  python main.py --validate                      check output.csv against the contract and the facts
"""
from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from campaign_agent.agent.loop import AGENT_ROUTES
from campaign_agent.config import CODE_DIR, DATASET_DIR, MODEL_OUTPUTS_DIR, REPO_ROOT, USAGE_LEDGER, Settings
from campaign_agent.data.store import Store
from campaign_agent.facts import case_facts
from campaign_agent.handlers.fallback import fallback_plan
from campaign_agent.render import jdump, plain_number, render_row, write_csv
from campaign_agent.validate_output import read_rows, validate_rows

if TYPE_CHECKING:
    from collections import Counter

    from campaign_agent.model.pool import ModelPool


def hold_row(store: Store, case_id: str) -> dict[str, str]:
    """Last-resort row if even the fallback fails: hold the spend and say so. Never empty, never missing."""
    req = store.requests[case_id]
    return {"case_id": case_id, "allocations_json": "[]", "unallocated_budget_usd": str(plain_number(req.budget_usd)),
            "decision_metrics_json": "[]", "creative_recommendations_json": "[]", "comparisons_json": "[]",
            "evidence_refs_json": jdump([{"source_id": case_id, "detail": "The case could not be analysed, so the spend is held."}]),
            "rationale": f"Hold the spend. The case could not be analysed from the records visible on {req.as_of}, so no ad is funded and the full budget stays unallocated."}


def fallback_row(store: Store, case_id: str) -> dict[str, str]:
    try:
        facts = case_facts(store, case_id)
        return render_row(store, facts, fallback_plan(store, facts))
    except Exception:
        return hold_row(store, case_id)


NIM_VISION_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"       # accepted a picture and read it correctly in the probe; mistral-large-4 answered 503, nemotron-3-ultra has no image input


def make_vision(settings: Settings) -> Callable[[str, str], dict]:
    """The vision sub-agent as a callable(media_path, focus): flash-lite first, the NIM vision model when flash-lite is out of quota. Own cache lookups."""
    from dataclasses import replace

    from campaign_agent.media.vision_agent import VisionRouter
    from campaign_agent.model.cache import ModelCache
    from campaign_agent.model.client import CachedModel
    from campaign_agent.model.usage import UsageLedger

    cache, ledger = ModelCache(MODEL_OUTPUTS_DIR / "cache"), UsageLedger(USAGE_LEDGER)
    vs = replace(settings, rpm=6.0, daily_calls=10_000)       # the pool owns the daily budgets; this only keeps the sub-agent slow and polite
    routes = [(CachedModel(cache, ledger, vs), "gemini-3.5-flash-lite")]
    if settings.nim_key or settings.offline:      # an offline replay needs the NIM route too: some recorded focused calls were answered by it (the cache is read, never called)
        from campaign_agent.model.nim import NimVisionBackend
        routes.append((CachedModel(cache, ledger, replace(settings, rpm=6.0, daily_calls=10_000), backend=NimVisionBackend(settings.nim_key or "offline")), NIM_VISION_MODEL))
    return VisionRouter(routes)


NIM_RPM, NIM_DAILY = 8.0, 5000      # the key is throttled well below 30 per minute in practice (429s above about 8 sustained)
NIM_CHAIN = "mistralai/mistral-large-4-1t-a52b,nvidia/nemotron-3-ultra-550b-a55b,nvidia/nemotron-3.5-super-vl-120b-a12b"      # tried in this order
PARALLEL = {"gemma-4-31b-it": 2, **{m: 3 for m in NIM_CHAIN.split(",")}}      # gemma is slow (2 requests per minute): at most two workers wait on it


def overflow_models(settings: Settings, a: argparse.Namespace) -> tuple[list[str], dict[str, tuple[float, int]]]:
    """Models used only when the primary pool is out of quota: gemma (own small rate) and, with a key, NVIDIA NIM (own 30 requests per minute)."""
    if a.no_backup:
        return [], {}
    backup = [m for m in os.environ.get("GEMINI_BACKUP_MODELS", "gemma-4-31b-it").split(",") if m]
    limits: dict[str, tuple[float, int]] = {}
    if settings.nim_key and not a.no_nim:
        for m in [m for m in (os.environ.get("NIM_MODELS") or NIM_CHAIN).split(",") if m]:
            backup.append(m)
            limits[m] = (NIM_RPM, NIM_DAILY)
    return backup, limits


def build_pool(settings: Settings, a: argparse.Namespace) -> ModelPool:
    from campaign_agent.model.cache import ModelCache
    from campaign_agent.model.pool import ModelPool
    from campaign_agent.model.usage import UsageLedger

    models = (a.models or os.environ.get("GEMINI_MODELS") or "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")
    backup, limits = overflow_models(settings, a)
    return ModelPool(ModelCache(MODEL_OUTPUTS_DIR / "agent"), UsageLedger(USAGE_LEDGER), settings, [m.strip() for m in models], backup=backup, limits=limits,
                     redo_models=[m for m in (a.redo_from or "").split(",") if m], max_parallel=PARALLEL)


def case_worker(store: Store, pool: ModelPool, vision: Callable[[str, str], dict], traces: Path, total: int) -> Callable[[tuple[int, str]], tuple[dict[str, str], str]]:
    """The function one worker thread runs per case: the agent, its trace, and the deterministic row if anything goes wrong."""
    from campaign_agent.agent.loop import run_case, save_trace

    def one(item: tuple[int, str]) -> tuple[dict[str, str], str]:
        i, cid = item
        try:
            res = run_case(store, pool, cid, vision=vision)
            save_trace(res, traces)
            print(f"[{i}/{total}] {cid} {res.route} turns={res.turns} cached={res.cached_turns}", flush=True)
            return res.row, res.route
        except Exception as e:      # the run never crashes and never skips a case
            print(f"[{i}/{total}] {cid} fallback_api_error {type(e).__name__}", flush=True)
            return fallback_row(store, cid), "fallback_api_error"
    return one


def report_split(routes: Counter, total: int) -> None:
    print("routes:", dict(routes))
    parts = {r: routes[r] for r in AGENT_ROUTES}
    agent_n = sum(parts.values())
    detail = ", ".join(f"{r.removeprefix('agent_')} {n}" for r, n in parts.items())
    print(f"SPLIT agent {agent_n} ({detail}) / fallback {total - agent_n} of {total} rows ({100 * agent_n / max(1, total):.1f}% from the agent)")


def run_agent(store: Store, ids: list[str], a: argparse.Namespace) -> list[dict[str, str]]:
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor

    settings = Settings.from_env(offline=a.offline)
    if not settings.offline and not settings.api_key and not settings.nim_key:
        settings = replace(settings, offline=True)        # no key: replay the recorded model outputs (cases without a recording take the deterministic route)
        print("no API key found: replaying recorded model outputs from model_outputs/", flush=True)
    pool = build_pool(settings, a)
    one = case_worker(store, pool, make_vision(settings), Path(a.traces), len(ids))
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        results = list(ex.map(one, enumerate(ids, 1)))
    routes = Counter(route for _, route in results)
    report_split(routes, len(ids))
    return [r for r, _ in results]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fallback", "agent"], default="agent", help="agent (default): the Gemini agent, replaying recorded outputs when there is no API key")
    ap.add_argument("--cases", help="comma separated case ids (default: all scored)")
    ap.add_argument("--out", default=None, help="where to write the CSV (default: output.csv in the project root)")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--samples", action="store_true", help="use the 37 sample cases instead of the scored ones")
    ap.add_argument("--offline", action="store_true", help="agent mode: answer only from recorded model outputs, never call the API")
    ap.add_argument("--workers", type=int, default=6, help="agent mode: cases worked in parallel (the pool keeps each model under its rate limit)")
    ap.add_argument("--redo-from", default="", help="comma separated models whose recorded answers are asked again of the primary pool (use with --no-backup)")
    ap.add_argument("--no-backup", action="store_true", help="do not use the backup model (gemma-4-31b-it) when the flash-lite pool is out of quota")
    ap.add_argument("--no-nim", action="store_true", help="do not use the NVIDIA NIM models (gemma only as overflow)")
    ap.add_argument("--models", help="comma separated model pool (default: env GEMINI_MODELS or the two flash-lite models)")
    ap.add_argument("--traces", default=str(CODE_DIR / "traces"), help="folder for one trace file per case")
    ap.add_argument("--demo", action="store_true", help="run a fully offline demo on made-up data with made-up recorded model answers (no dataset, no API key); writes --out only if given")
    a = ap.parse_args(argv)
    if a.demo:
        from campaign_agent.demo.runner import run_demo
        ignored = sorted({tok.split("=")[0] for tok in (argv if argv is not None else sys.argv[1:]) if tok.startswith("--")} - {"--demo", "--out"})
        if ignored:
            print(f"warning: --demo ignores {', '.join(ignored)}; it only accepts --out", file=sys.stderr)
        out = Path(a.out) if a.out is not None else None
        return 1 if run_demo(out)[1] else 0
    a.out = a.out or str(REPO_ROOT / "output.csv")
    store = Store(DATASET_DIR)
    ids = a.cases.split(",") if a.cases else (store.sample_case_ids() if a.samples else store.scored_ids())
    if a.validate:
        errs = validate_rows(store, read_rows(Path(a.out)), ids)
        for e in errs[:50]:
            print(*e)
        print(f"{len(errs)} problems in {a.out}")
        return 1 if errs else 0
    rows = run_agent(store, ids, a) if a.mode == "agent" else [fallback_row(store, c) for c in ids]
    write_csv(a.out, rows)
    errs = validate_rows(store, rows, ids)
    print(f"wrote {len(rows)} rows to {a.out}; validator problems: {len(errs)}")
    for e in errs[:30]:
        print(*e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
