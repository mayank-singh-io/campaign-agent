"""Compare a produced file with dataset/sample_output.csv field by field (allocations, unallocated, metric objects, evidence ids).

  python scripts/compare_samples.py [path-to-produced-csv]     (default: runs the fallback handler on the 37 samples)
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign_agent.config import DATASET_DIR  # noqa: E402
from campaign_agent.data.store import Store  # noqa: E402


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def alloc_set(r):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], a["allocation_usd"]) for a in json.loads(r["allocations_json"]))


def _core(m):
    """Compare values, statuses and limits; the counts behind a rate (numerator, denominator) are extra detail the samples show only sometimes."""
    out = dict(m)
    out["secondary"] = {k: v for k, v in m["secondary"].items() if k not in ("numerator", "denominator")}
    return out


def metric_map(r):
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): _core(m) for m in json.loads(r["decision_metrics_json"])}


def compare(got: dict, want: dict, verbose=True):
    tot = dict(alloc=0, unalloc=0, metrics=0, evidence_ids=0, n=0)
    bad = []
    for cid, w in want.items():
        g = got.get(cid)
        if g is None:
            bad.append((cid, "missing"))
            continue
        tot["n"] += 1
        a_ok = alloc_set(g) == alloc_set(w)
        u_ok = float(g["unallocated_budget_usd"]) == float(w["unallocated_budget_usd"])
        gm, wm = metric_map(g), metric_map(w)
        m_ok = all(k in gm and gm[k]["primary"] == wm[k]["primary"] and gm[k]["secondary"] == wm[k]["secondary"] for k in wm)
        gi = {e["source_id"] for e in json.loads(g["evidence_refs_json"])}
        wi = {e["source_id"] for e in json.loads(w["evidence_refs_json"])}
        e_ok = wi <= gi
        tot["alloc"] += a_ok
        tot["unalloc"] += u_ok
        tot["metrics"] += m_ok
        tot["evidence_ids"] += e_ok
        if not (a_ok and u_ok):
            bad.append((cid, f"alloc {alloc_set(g)} vs {alloc_set(w)}; unalloc {g['unallocated_budget_usd']} vs {w['unallocated_budget_usd']}"))
    if verbose:
        print(tot)
        for b in bad:
            print(*b)
    return tot, bad


if __name__ == "__main__":
    want = load(DATASET_DIR / "sample_output.csv")
    if len(sys.argv) > 1:
        got = load(sys.argv[1])
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from main import fallback_row  # type: ignore[attr-defined]  # the repo-root main.py, not evaluation/main.py
        store = Store(DATASET_DIR)
        got = {c: fallback_row(store, c) for c in want}
    compare(got, want)
