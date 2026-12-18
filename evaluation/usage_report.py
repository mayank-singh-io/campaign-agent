"""Builds evaluation/usage_report.md from the usage ledger (model_outputs/usage.jsonl) and the scored traces.

  python evaluation/usage_report.py [--out evaluation/usage_report.md]

Every live and cached model call the project made is one ledger line. Cost is 0 USD: only the Gemini free tier was used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign_agent.config import CODE_DIR, USAGE_LEDGER  # noqa: E402
from campaign_agent.model.usage import UsageLedger  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "usage_report.md"))
    ap.add_argument("--traces", default=str(CODE_DIR / "traces"))
    a = ap.parse_args(argv)
    ev = UsageLedger(USAGE_LEDGER).events()
    live = [e for e in ev if not e.get("cached")]
    ok = [e for e in live if not e.get("failed")]
    by_model: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_day: defaultdict[str, Counter[str]] = defaultdict(Counter)
    by_purpose: Counter[str] = Counter()
    for e in ev:
        m = e.get("model", "?")
        c = by_model[m]
        if e.get("cached"):
            c["cached"] += 1
        elif e.get("failed"):
            c["failed"] += 1
        else:
            c["live"] += 1
            c["in"] += e.get("input_tokens", 0)
            c["out"] += e.get("output_tokens", 0)
        if not e.get("cached"):
            day = datetime.fromtimestamp(e.get("ts", 0), UTC).strftime("%Y-%m-%d")
            by_day[day]["failed" if e.get("failed") else "live"] += 1
        by_purpose[str(e.get("purpose", "?")).split(":")[0]] += 1
    routes: Counter[str] = Counter()
    turns: list[int] = []
    tdir = Path(a.traces)
    for p in sorted(tdir.glob("*.json")) if tdir.exists() else []:
        t = json.loads(p.read_text(encoding="utf-8"))
        routes[t["route"]] += 1
        turns.append(t.get("model_turns", 0))
    out = ["# Usage report", "",
           "All model usage of this project, built from `model_outputs/usage.jsonl` (one line per model call, live or served from the cache). Free tier only, so cost is **0.00 USD**.", "",
           f"- Ledger lines: {len(ev)}; live successful calls: {len(ok)}; live failed calls: {len(live) - len(ok)}; served from the cache: {len(ev) - len(live)}",
           f"- Input tokens (live): {sum(e.get('input_tokens', 0) for e in ok):,}; output tokens (live): {sum(e.get('output_tokens', 0) for e in ok):,}",
           "- Estimated cost: 0.00 USD (Gemini free tier; no paid usage)", "",
           "## By model", "", "| Model | Live calls | Failed | Cached | Input tokens | Output tokens |", "|---|---|---|---|---|---|"]
    for m, c in sorted(by_model.items()):
        out.append(f"| {m} | {c['live']} | {c['failed']} | {c['cached']} | {c['in']:,} | {c['out']:,} |")
    out += ["", "## By day (UTC)", "", "| Day | Live calls | Failed |", "|---|---|---|"]
    out += [f"| {d} | {c['live']} | {c['failed']} |" for d, c in sorted(by_day.items())]
    out += ["", "## By purpose", "", "| Purpose | Calls |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(by_purpose.items())]
    if turns:
        out += ["", "## Agent runs (from the traces)", "", f"- Cases traced: {len(turns)}; model turns per case: mean {sum(turns) / len(turns):.2f}, max {max(turns)}",
                "- Routes: " + ", ".join(f"{k} {v}" for k, v in sorted(routes.items()))]
    out += ["", "Quota handling: each model has its own counter (at most 400 live calls per quota day, 12 per minute); the quota day resets at 08:00 UTC. "
            "Cases the quota could not cover took the deterministic route and are labelled `fallback_quota` in the traces and in `evaluation.md`.", ""]
    Path(a.out).write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
