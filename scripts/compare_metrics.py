"""Read-only: compare metrics.py against every decision_metrics object in dataset/sample_output.csv. Prints mismatches by field."""
import collections
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign_agent.config import DATASET_DIR  # noqa: E402
from campaign_agent.data.store import Store  # noqa: E402
from campaign_agent.metrics import ad_scope_metrics  # noqa: E402


def num(x):
    return None if x is None else Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def compare(store, sample_rows):
    stats: collections.Counter[tuple] = collections.Counter()
    bad: list = []
    for case_id, row in sample_rows.items():
        req = store.requests[case_id]
        for obj in json.loads(row["decision_metrics_json"]):
            ad, sid = obj["ad_variant_id"], obj["scope"]["scope_id"]
            m = ad_scope_metrics(store, req, sid, ad)
            checks = {
                "spend": num(obj.get("spend_usd")) == m.spend_usd if "spend_usd" in obj else None,
                "outcomes": obj.get("qualifying_outcomes") == m.outcomes if "qualifying_outcomes" in obj else None,
                "primary.value": num(obj["primary"]["value"]) == m.primary.value,
                "primary.status": obj["primary"]["status"] == m.primary.status,
                "primary.unit": obj["primary"]["unit"] == m.primary.unit,
                "secondary.value": num(obj["secondary"]["value"]) == m.secondary.value,
                "secondary.status": obj["secondary"]["status"] == m.secondary.status,
                "secondary.meets": obj["secondary"]["meets_limit"] == m.secondary.meets_limit,
                "secondary.limit": num(obj["secondary"]["limit"]) == m.secondary.limit,
                "secondary.operator": obj["secondary"]["operator"] == m.secondary.operator,
            }
            for k, ok in checks.items():
                if ok is None:
                    continue
                stats[(k, ok)] += 1
                if not ok:
                    bad.append((case_id, ad, sid, k))
            stats[("objects", True)] += 1
    return stats, bad


if __name__ == "__main__":
    store = Store(DATASET_DIR)
    with (DATASET_DIR / "sample_output.csv").open(encoding="utf-8", newline="") as f:
        rows = {r["case_id"]: r for r in csv.DictReader(f)}
    stats, bad = compare(store, rows)
    print("objects compared:", stats[("objects", True)])
    for (k, ok), v in sorted(stats.items(), key=str):
        if k != "objects":
            print(f"  {k:20s} {'match' if ok else 'MISMATCH'}: {v}")
    by = collections.Counter((c, k) for c, _, _, k in bad)
    for (c, k), v in sorted(by.items()):
        print("   ", c, k, v)
