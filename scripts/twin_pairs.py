"""Find twin requests (same campaign, same wording, exactly one number differs) and compare what the agent decided for each twin.

  python scripts/twin_pairs.py [--csv output.csv] [--traces traces]

For every pair it prints the changed number, whether the two outputs differ (allocations, unallocated, comparisons), and whether the deterministic
baseline differs. A pair FAILS the sanity check when the question text says the number matters but the outputs are identical, or the outputs differ
although neither the number nor the evidence changed anything the baseline sees (flagged for reading, not auto-judged).
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from campaign_agent.config import CODE_DIR, DATASET_DIR, REPO_ROOT  # noqa: E402
from campaign_agent.data.store import Store  # noqa: E402

NUM = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")


def is_rule_number(tok: str) -> bool:
    """A money amount, percentage or small count (like 0 and 1) is a rule number; a bare number of four or more digits is a record number."""
    digits = tok.strip("$%").replace(",", "")
    return tok.startswith("$") or tok.endswith("%") or (digits.isdigit() and len(digits) <= 3)


def twins(store: Store) -> list[tuple[str, str, str, str]]:
    groups = defaultdict(list)
    for cid in store.scored_ids():
        r = store.requests[cid]
        key = (r.campaign_id, NUM.sub("#", r.question))
        groups[key].append(cid)
    out = []
    for ids in groups.values():
        for a, b in combinations(ids, 2):
            na, nb = NUM.findall(store.requests[a].question), NUM.findall(store.requests[b].question)
            diff = [(x, y) for x, y in zip(na, nb) if x != y]
            if len(diff) == 1:
                out.append((a, b, diff[0][0], diff[0][1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--traces", default=str(CODE_DIR / "traces"))
    a = ap.parse_args()
    store = Store(DATASET_DIR)
    with open(a.csv, encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    pairs = [t for t in twins(store) if t[0] in rows and t[1] in rows]
    only_rule = [t for t in pairs if is_rule_number(t[2]) or is_rule_number(t[3])]
    print(f"{len(pairs)} twin pairs with both rows present ({len(only_rule)} differ by a rule number, the rest by a record number)")
    bad = 0

    def trace(c: str) -> dict:
        p = Path(a.traces) / f"{c}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"route": "no_trace", "steps": []}

    def deviated(t: dict) -> bool:
        checks = [s for s in t["steps"] if s["kind"] == "reference_check"]
        return bool(checks) and not checks[-1]["agrees"]

    for x, y, nx, ny in pairs:
        rx, ry, tx, ty = rows[x], rows[y], trace(x), trace(y)
        sig = lambda r: (r["allocations_json"], r["unallocated_budget_usd"], r["comparisons_json"])
        flags = []
        if not (tx["route"].startswith("agent") and ty["route"].startswith("agent")):
            flags.append("FALLBACK")
        if deviated(tx) != deviated(ty):
            flags.append("INCONSISTENT_DEVIATION")
        if sig(rx) == sig(ry):
            flags.append("SAME_OUTPUT")
        kind = "rule" if (is_rule_number(nx) or is_rule_number(ny)) else "record"
        bad += bool(flags)
        print(f"{x} vs {y} [{kind}] {nx} -> {ny} | {tx['route']} / {ty['route']} | deviated {deviated(tx)} / {deviated(ty)} | {','.join(flags) or 'ok'}")
    print(f"{bad} of {len(pairs)} pairs flagged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
