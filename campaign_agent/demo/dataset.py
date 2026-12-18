"""A tiny made-up dataset for `python main.py --demo`. Everything here is invented: the brand, the ads, the numbers and the notes.

It is written to a temporary folder in the same file layout the real loader expects (CSV requests, briefs as markdown, one SQLite file per table),
so the demo runs the real data layer, tools, guardrails and renderer. Nothing from any real dataset is used.
"""
from __future__ import annotations

import csv
import sqlite3
from dataclasses import fields
from pathlib import Path

from ..data import models as m
from ..ids import resolve

rid = resolve        # for the ids written inline further down

AS_OF, DEADLINE = "2026-02-10", "2026-02-28"
EVENT, SECONDARY = "first_order_confirmed", "refund_rate"
FINAL_NOTE = "Final deduplicated first-order count after reconciliation."

BRIEF = resolve("""# Brightleaf Tea · Win the first cold-brew order

- **Campaign ID** `campaign_{1}`

## What the campaign is about

Brightleaf Tea is a fictional tea brand. This campaign wants new customers to place a first cold-brew order.

## Success criteria

- **Primary metric** Cost per confirmed first order
- **Qualifying outcome** A confirmed first cold-brew order, counted once per customer

## Budget

- **Total budget** USD 300
- **Testing allowance** USD 100
- **Decision deadline** 2026-02-28
""")

REQUESTS = resolve([
    # case_id, question, budget
    ("case_{1}", "Where should the 100 dollars go this week? Fund only what the evidence confirms and keep the refund rate within the limit.", 100),
    ("case_{2}", "Which ad should get the 90 dollar budget? Only fund results that are confirmed.", 90),
    ("case_{3}", "Fund the best ad and propose a follow-up test of the opening line. The signed terms in the limit notes give the price per arm.", 100),
])

ADS = resolve([
    ("ad_{1}", "Brightleaf cold brew: your first box ships free.", "Order Now"),
    ("ad_{2}", "Ten teas, one box. Try Brightleaf this week.", "Shop Now"),
    ("ad_{3}", "Brightleaf cold brew: free shipping, and your first box is on us.", "Order Now"),
])

# scope_id, case, region, eligible, cap
SCOPES = resolve([("scope_{1}", "case_{1}", "Riverton", 1, 60.0), ("scope_{2}", "case_{1}", "Lakeside", 1, 50.0), ("scope_{3}", "case_{1}", "Hillcrest", 0, 40.0),
          ("scope_{4}", "case_{2}", "Riverton", 1, 80.0), ("scope_{5}", "case_{3}", "Riverton", 1, 70.0)])

# delivery_id, scope, ad, spend, first orders (None = still pending), refunds, settles_on
DELIVERIES = resolve([
    ("delivery_{1}", "scope_{1}", "ad_{1}", 40.0, 10, 0, None), ("delivery_{2}", "scope_{1}", "ad_{2}", 30.0, 5, 1, None),
    ("delivery_{3}", "scope_{2}", "ad_{1}", 30.0, 5, 0, None), ("delivery_{4}", "scope_{2}", "ad_{2}", 20.0, 5, 0, None),
    ("delivery_{5}", "scope_{3}", "ad_{1}", 20.0, 8, 0, None),
    ("delivery_{6}", "scope_{4}", "ad_{3}", 40.0, None, None, "2026-02-20"), ("delivery_{7}", "scope_{4}", "ad_{1}", 30.0, 6, 2, None),
    ("delivery_{8}", "scope_{5}", "ad_{1}", 35.0, 7, 0, None), ("delivery_{9}", "scope_{5}", "ad_{3}", 35.0, 10, 0, None)
])


def _table(con: sqlite3.Connection, name: str, cls: type, rows: list[tuple]) -> None:
    cols = [f.name for f in fields(cls)]
    con.execute(f'CREATE TABLE {name} ({", ".join(cols)})')
    con.executemany(f'INSERT INTO {name} VALUES ({", ".join("?" * len(cols))})', rows)
    con.commit()


def _db(folder: Path, name: str, table: str, cls: type, rows: list[tuple]) -> None:
    con = sqlite3.connect(folder / name)
    try:
        _table(con, table, cls, rows)
    finally:
        con.close()


def build_demo_dataset(folder: Path) -> Path:
    """Write the made-up dataset into `folder` (created if needed) and return it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "campaign_briefs").mkdir(exist_ok=True)
    (folder / "campaign_briefs" / "brightleaf.md").write_text(BRIEF, encoding="utf-8")
    head = [f.name for f in fields(m.Request)]
    for name, rows in (("marketing_requests.csv", REQUESTS), ("sample_marketing_requests.csv", [])):
        with (folder / name).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(head)
            for cid, q, budget in rows:
                w.writerow([cid, rid("campaign_{1}"), q, AS_OF, DEADLINE, budget, "cost_per_outcome", EVENT, "", "", SECONDARY, "<=", 5.0])
    _db(folder, "ads.sqlite", "ads", m.Ad, [(a, rid("campaign_{1}"), copy, cta, "", "campaign", "brightleaf") for a, copy, cta in ADS])
    _db(folder, "case_scopes.sqlite", "case_scopes", m.Scope,
        [(s, c, "US", region, "new customers", "social", "feed", None, None, "en", None, el, cap) for s, c, region, el, cap in SCOPES])
    _db(folder, "delivery_report.sqlite", "delivery_report", m.Delivery,
        [(d, s, "2026-02-03", spend * 100, spend * 4, None, None, spend, a) for d, s, a, spend, *_ in DELIVERIES])
    outcomes, secondaries = [], []
    for i, (d, s, a, spend, orders, refunds, settles) in enumerate(DELIVERIES, 1):
        outcomes.append((f"outcome-report_{i}", d, EVENT, "outcome", orders, "2026-02-08", settles, FINAL_NOTE if orders is not None else "The cohort review is still open."))
        secondaries.append((f"secondary-report_{i}", d, SECONDARY, refunds, orders, 14, "2026-02-08", settles))
    _db(folder, "outcome_reports.sqlite", "outcome_reports", m.Outcome, outcomes)
    _db(folder, "secondary_reports.sqlite", "secondary_reports", m.Secondary, secondaries)
    _db(folder, "ad_limits.sqlite", "ad_limits", m.AdLimit, [
        (rid("ad-limit_{1}"), rid("scope_{1}"), rid("ad_{1}"), 90.0, None, "2026-01-05", "2026-01-05", "Provisional sign-off from the first review."),
        (rid("ad-limit_{2}"), rid("scope_{1}"), rid("ad_{1}"), 55.0, None, "2026-02-01", "2026-02-01", "Signed sign-off covering this booking."),
        (rid("ad-limit_{3}"), rid("scope_{5}"), rid("ad_{3}"), None, None, "2026-02-01", "2026-02-01", "Signed test terms for this placement: $12 per arm, no setup fee."),
    ])
    _db(folder, "ab_tests.sqlite", "ab_tests", m.AbArm, [
        (rid("comparison_{1}"), rid("arm_{1}"), rid("delivery_{8}"), "random split", "opening line", "audience, placement, budget", "2026-02-08"),
        (rid("comparison_{1}"), rid("arm_{2}"), rid("delivery_{9}"), "random split", "opening line", "audience, placement, budget", "2026-02-08")])
    _db(folder, "video_segment_metrics.sqlite", "video_segment_metrics", m.Segment, [])
    return folder
