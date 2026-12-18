"""P1: the deterministic base always gives a valid file and reproduces the sample allocations."""
import sys

import pytest

from campaign_agent.config import CODE_DIR, DATASET_DIR
from campaign_agent.data.store import Store
from campaign_agent.render import write_csv
from campaign_agent.validate_output import read_rows, validate_rows

sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "scripts"))
from compare_samples import compare, load  # noqa: E402

from campaign_agent.ids import resolve as rid
from main import fallback_row, hold_row  # noqa: E402


@pytest.fixture(scope="module")
def store():
    return Store(DATASET_DIR)


def test_fallback_gives_valid_rows_for_all_scored_and_sample_cases(store, tmp_path):
    ids = store.scored_ids() + store.sample_case_ids()
    rows = [fallback_row(store, c) for c in ids]
    assert validate_rows(store, rows, ids) == []
    out = tmp_path / "o.csv"
    write_csv(out, rows)
    assert b"\r" not in out.read_bytes()
    assert validate_rows(store, read_rows(out), ids) == []


def test_fallback_reproduces_all_sample_allocations(store):
    want = load(DATASET_DIR / "sample_output.csv")
    got = {c: fallback_row(store, c) for c in want}
    tot, bad = compare(got, want, verbose=False)
    assert tot["alloc"] == tot["unalloc"] == tot["metrics"] == len(want) and bad == []


def test_hold_row_is_never_empty_and_valid(store):
    ids = store.scored_ids()[:5]
    rows = [hold_row(store, c) for c in ids]
    assert all(r["rationale"] and r["evidence_refs_json"] for r in rows)
    assert validate_rows(store, rows, ids) == []


def test_validator_catches_broken_rows(store):
    cid = store.scored_ids()[0]
    r = fallback_row(store, cid)
    bad = dict(r, unallocated_budget_usd="9999")
    assert any(e[1] == "budget" for e in validate_rows(store, [bad], [cid]))
    assert any(e[1] == "missing" for e in validate_rows(store, [], [cid]))
    assert any(e[1] == "evidence" for e in validate_rows(store, [dict(r, evidence_refs_json=rid('[{"source_id":"outcome-report_{999999}","detail":"x"}]'))], [cid]))
