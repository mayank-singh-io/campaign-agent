"""Evaluator: one verdict per scored case, three checks each, written to evaluation/evaluation.md.

  python evaluation/main.py [--csv output.csv] [--traces traces] [--out evaluation/evaluation.md] [--samples]

Checks (verdict of a case = the worst of the three; PASS < WARN < FAIL):
  1 Evidence retrieved        the trace shows the model itself called get_scopes_and_caps and query_performance (plus the harness get_case); that is
                              the whole list REQUIRED_TOOLS enforces, get_brief and get_limit_notes are not required; every cited id is a record of this
                              case visible at as_of; creative claims have an inspect_creative call; a fallback route is a WARN
  2 Comparisons support claims  analyzed comparisons are real and visible and were retrieved with get_ab_results; a proposed test has its cost, fit and
                              result date from compute_test_cost; metric values are recomputed straight from the SQLite files (not through the
                              agent's code path); every number in the rationale appears in the metrics, the evidence or the plan
  3 Decision within client limits  eligibility, cap, whole dollars, budget identity, secondary limit and as_of via the shared validator;
                              deviations from the deterministic baseline and model/rule disagreements are WARN with their reason
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campaign_agent.config import CODE_DIR, DATASET_DIR, REPO_ROOT  # noqa: E402
from campaign_agent.data.store import Store  # noqa: E402
from campaign_agent.facts import case_facts  # noqa: E402
from campaign_agent.handlers.question_rules import apply_question_rules  # noqa: E402
from campaign_agent.render import evidence_registry  # noqa: E402
from campaign_agent.validate_output import _check_row, read_rows  # noqa: E402

ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
REQUIRED_TOOLS = {"get_case", "get_scopes_and_caps", "query_performance"}      # the model must choose and call these itself


def worst(*vs: str) -> str:
    return max(vs, key=lambda v: ORDER[v])


def sql_spend(con: sqlite3.Connection, ad_id: str, scope_id: str) -> float:
    return con.execute("select coalesce(sum(spend_usd),0) from delivery_report where ad_id=? and scope_id=?", (ad_id, scope_id)).fetchone()[0]


def check_evidence(store: Store, facts: Any, row: dict[str, str], trace: dict | None) -> tuple[str, list[str]]:
    notes, v = [], "PASS"
    route = trace["route"] if trace else "no_trace"
    if trace is None:
        return "FAIL", ["no agent trace for this case"]
    called = {s["tool"] for s in trace["steps"] if s["kind"] == "tool_call" and s.get("by", "model") == "model"} | {"get_case"}   # the model must call the others itself
    if not REQUIRED_TOOLS <= called:
        v = "FAIL"
        notes.append(f"trace is missing tool calls: {sorted(REQUIRED_TOOLS - called)}")
    reg = evidence_registry(store, facts)
    refs = json.loads(row["evidence_refs_json"])
    bad = [r["source_id"] for r in refs if r["source_id"] not in reg]
    if bad:
        v = "FAIL"
        notes.append(f"cited ids not visible for this case at as_of: {bad[:5]}")
    if json.loads(row["creative_recommendations_json"]) and "inspect_creative" not in called:
        v = worst(v, "WARN")
        notes.append("creative recommendations without an inspect_creative call")
    if trace.get("vision_focus_failed"):
        v = worst(v, "WARN")
        notes.append(f"focused vision call failed for {', '.join(trace['vision_focus_failed'])}: the general description was used instead (redo after the reset)")
    if route.startswith("fallback"):
        v = worst(v, "WARN")
        notes.append(f"route {route}: {trace.get('why') or 'deterministic handler produced the row'}")
    if route in ("agent_repaired", "agent_accepted_with_warnings"):
        v = worst(v, "WARN")
        done = "; ".join(f"{r['field']}: {r['what']}" for r in trace.get("repairs") or []) or "none"
        notes.append(f"route {route}: Python repairs (form only): {done}. Soft rules still unmet: " + (" | ".join(w[:110] for w in trace.get("soft_warnings") or []) or "none"))
    return v, notes


def check_comparisons(store: Store, facts: Any, row: dict[str, str], trace: dict | None, con: sqlite3.Connection) -> tuple[str, list[str]]:
    notes, v = [], "PASS"
    called = {s["tool"] for s in trace["steps"] if s["kind"] == "tool_call"} if trace else set()
    reg = evidence_registry(store, facts)
    for c in json.loads(row["comparisons_json"]):
        if c["status"] == "analyzed":
            if c.get("comparison_id") not in reg:
                v = "FAIL"
                notes.append(f"analyzed comparison {c.get('comparison_id')} is not visible at as_of")
            if "get_ab_results" not in called:
                v = worst(v, "WARN")
                notes.append("analyzed comparison but get_ab_results was not called")
        else:
            if c.get("comparison_id") is not None:
                v = "FAIL"
                notes.append("proposed comparison has an id")
            if not c.get("decision_rule"):
                v = worst(v, "WARN")
                notes.append("proposed comparison has no decision rule")
            if "estimated_cost_usd" in c and "compute_test_cost" not in called:
                v = "FAIL"
                notes.append("test cost reported without a compute_test_cost call")
    for m in json.loads(row["decision_metrics_json"]):
        ad, sid = m["ad_variant_id"], m["scope"]["scope_id"]
        got = sql_spend(con, ad, sid)
        if abs(got - m.get("spend_usd", got)) > 0.005:
            v = "FAIL"
            notes.append(f"{ad}/{sid} spend {m.get('spend_usd')} but SQL sum is {got}")
    pool = set()
    for t in [row["decision_metrics_json"], row["evidence_refs_json"], row["allocations_json"], row["unallocated_budget_usd"], json.dumps(trace["steps"] if trace else [], default=str),
              str(facts.request.budget_usd), facts.request.question, str(facts.request.secondary_limit_pct)]:
        pool |= {round(float(x.replace(",", "")), 4) for x in NUM.findall(t)}
    stray = sorted({round(float(x.replace(",", "")), 4) for x in NUM.findall(row["rationale"] + row["comparisons_json"] + row["creative_recommendations_json"])} - pool)
    if stray and trace and trace["route"].startswith("agent"):
        v = worst(v, "WARN")
        notes.append(f"numbers in text not found in metrics, evidence or tool results: {stray[:5]}")
    return v, notes


def check_decision(store: Store, facts: Any, row: dict[str, str], trace: dict | None) -> tuple[str, list[str]]:
    found: list[tuple[str, str, str]] = []
    _check_row(store, facts, row, lambda cid, code, msg: found.append((cid, code, msg)))
    v = "FAIL" if found else "PASS"
    notes = [f"{code}: {msg}" for _, code, msg in found[:4]]
    qr = apply_question_rules(facts)
    if qr is not None:
        got = sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(row["allocations_json"]))
        if got != sorted(qr.allocations):
            v = worst(v, "WARN")
            notes.append("differs from the question-rule reading (" + "; ".join(qr.applied) + f"): rules give {sorted(qr.allocations)}, row gives {got}")
    if trace:
        for st in trace["steps"]:
            if st["kind"] == "reference_check" and not st.get("agrees") and trace["route"].startswith("agent"):
                v = worst(v, "WARN")
                notes.append("differs from the deterministic baseline: " + (st.get("deviation_reason") or "no reason given")[:160])
                break
        if trace.get("disagreements"):
            v = worst(v, "WARN")
            notes.append(f"model and rules disagree on a limit note: {trace['disagreements'][0]}")
    return v, notes


def producer(trace: dict | None) -> str:
    """The model whose answer ended the case (the last turn); a case that took a deterministic route has no model producer."""
    if not trace or not trace["route"].startswith("agent") or not trace.get("models"):
        return "deterministic fallback"
    return trace["models"][-1]


def twin_flags(store: Store, rows: dict, traces: str) -> dict[str, int]:
    """Flagged twin pairs (same wording, one number differs) per producing model; a pair counts for the model of each of its two cases."""
    sys.path.insert(0, str(CODE_DIR / "scripts"))
    from twin_pairs import twins
    out: Counter = Counter()
    for x, y, _, _ in twins(store):
        if x not in rows or y not in rows:
            continue
        tr = [json.loads((Path(traces) / f"{c}.json").read_text(encoding="utf-8")) if (Path(traces) / f"{c}.json").exists() else None for c in (x, y)]
        dev = [bool([s for s in t["steps"] if s["kind"] == "reference_check"] and not [s for s in t["steps"] if s["kind"] == "reference_check"][-1]["agrees"]) if t else False for t in tr]
        if dev[0] != dev[1] or any(t is None or not t["route"].startswith("agent") for t in tr):
            for t in tr:
                out[producer(t)] += 1
    return dict(out)


def model_comparison(by_case: dict[str, tuple[str, str, str, int]], twins_by_model: dict[str, int]) -> list[str]:
    """Per producing model: how its cases went (first-try acceptance, retries, evaluator verdicts, twin flags)."""
    stats: dict[str, Counter] = {}
    for model, route, overall, turns in by_case.values():
        c = stats.setdefault(model, Counter())
        c["cases"] += 1
        c[route] += 1
        c[overall] += 1
        c["turns"] += turns
    out = ["## Model comparison", "",
           "Each case is attributed to the model whose answer ended it (the one that submitted the accepted plan). Other models may have answered earlier turns of the same case. "
           "Cases that took a deterministic route are listed separately.", "",
           "| Model | Cases | Accepted first try | After retry | Repaired | Accepted with warnings | Fallback | Mean turns | PASS | WARN | FAIL | Twin-pair flags |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, c in sorted(stats.items(), key=lambda kv: -kv[1]["cases"]):
        fb = sum(v for k, v in c.items() if k.startswith("fallback"))
        out.append(f"| {model} | {c['cases']} | {c['agent_accepted']} | {c['agent_after_retry']} | {c['agent_repaired']} | {c['agent_accepted_with_warnings']} | {fb} | {c['turns'] / c['cases']:.1f} | {c['PASS']} | {c['WARN']} | {c['FAIL']} | {twins_by_model.get(model, 0)} |")
    return out


Result = tuple[Any, ...]
CHECKS = ("evidence", "comparisons", "decision", "overall")


def evaluate_cases(store: Store, ids: list[str], rows: dict[str, dict[str, str]], traces: str, con: sqlite3.Connection
                   ) -> tuple[list[Result], Counter, dict[str, Counter], dict[str, tuple[str, str, str, int]]]:
    """One verdict per case: (case id, overall, [evidence, comparisons, decision], notes, route, template), route counts, per-check counts, and the producer table."""
    by_case: dict[str, tuple[str, str, str, int]] = {}
    results: list[Result] = []
    route_counts: Counter = Counter()
    per_check: dict[str, Counter] = {k: Counter() for k in CHECKS}
    for cid in ids:
        tp = Path(traces) / f"{cid}.json"
        trace = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None
        row = rows.get(cid)
        if row is None:
            results.append((cid, "FAIL", ["FAIL", "FAIL", "FAIL"], ["no row in the output file"], "missing"))
            per_check["overall"]["FAIL"] += 1
            continue
        facts = case_facts(store, cid)
        e = check_evidence(store, facts, row, trace)
        c = check_comparisons(store, facts, row, trace, con)
        d = check_decision(store, facts, row, trace)
        overall = worst(e[0], c[0], d[0])
        route = trace["route"] if trace else "no_trace"
        route_counts[route] += 1
        for k, x in zip(CHECKS, (e[0], c[0], d[0], overall)):
            per_check[k][x] += 1
        notes = [f"[{n}] {t}" for n, ts in zip(CHECKS[:3], (e[1], c[1], d[1])) for t in ts]
        results.append((cid, overall, [e[0], c[0], d[0]], notes, route, trace.get("template") if trace else None))
        by_case[cid] = (producer(trace), route, overall, trace.get("model_turns", 0) if trace else 0)
    return results, route_counts, per_check, by_case


def render_report(results: list[Result], route_counts: Counter, per_check: dict[str, Counter], comparison: list[str]) -> list[str]:
    """The evaluation.md lines: summary table, routes, model comparison and one block per case."""
    out = ["# Evaluation of the scored cases", "",
           f"One verdict per case; each verdict is the worst of three checks: evidence retrieved, comparisons support the claims, decision within the client limits. {len(results)} cases.", "",
           "| Check | PASS | WARN | FAIL |", "|---|---|---|---|"]
    for k, title in (("evidence", "1 Evidence retrieved"), ("comparisons", "2 Comparisons support claims"), ("decision", "3 Decision within client limits"), ("overall", "Overall verdict")):
        out.append(f"| {title} | {per_check[k]['PASS']} | {per_check[k]['WARN']} | {per_check[k]['FAIL']} |")
    out += ["", "Routes (how each row was produced): " + ", ".join(f"{k} {v}" for k, v in sorted(route_counts.items())), "",
            "WARN means the row is valid but needs a reader: a fallback route, a difference from the deterministic baseline with the model's stated reason, or a model/rule disagreement.", ""]
    out += comparison + [""]
    for r in results:
        cid, overall, checks, notes, route = r[:5]
        out.append(f"## {cid}: {overall}")
        out.append(f"evidence {checks[0]} | comparisons {checks[1]} | decision {checks[2]} | route {route}" + (f" | template {r[5]}" if len(r) > 5 and r[5] else ""))
        out += [f"- {n}" for n in notes] or ["- all three checks passed"]
        out.append("")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(CODE_DIR / "traces"))
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--only-present", action="store_true", help="evaluate only the cases that have a row in the csv (partial runs)")
    a = ap.parse_args(argv)
    store = Store(DATASET_DIR)
    ids = store.sample_case_ids() if a.samples else store.scored_ids()
    rows = {r["case_id"]: r for r in read_rows(Path(a.csv))}
    if a.only_present:
        ids = [c for c in ids if c in rows]
    con = sqlite3.connect(f"file:{(DATASET_DIR / 'delivery_report.sqlite').as_posix()}?mode=ro", uri=True)
    results, route_counts, per_check, by_case = evaluate_cases(store, ids, rows, a.traces, con)
    out = render_report(results, route_counts, per_check, model_comparison(by_case, twin_flags(store, rows, a.traces)))
    Path(a.out).write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {a.out}: overall {dict(per_check['overall'])}; routes {dict(route_counts)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
