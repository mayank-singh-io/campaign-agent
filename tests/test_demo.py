"""The offline demo (`python main.py --demo`): made-up data, recorded made-up model answers, real loop and guardrails. Needs no dataset and no key."""
import json

from campaign_agent.demo.runner import run_demo
from campaign_agent.ids import resolve as rid


def test_demo_runs_offline_and_the_output_validates():
    results, problems = run_demo(quiet=True)
    assert problems == []
    assert [r.case_id for r in results] == [rid("case_{1}"), rid("case_{2}"), rid("case_{3}")]


def test_demo_shows_a_guardrail_rejection_then_a_fixed_plan():
    first_case = run_demo(quiet=True)[0][0]
    attempts = [s for s in first_case.trace["steps"] if s["kind"] == "submit_plan"]
    assert [s["ok"] for s in attempts] == [False, True]
    assert any(e.startswith("G3") for e in attempts[0]["errors"])
    assert first_case.route == "agent_after_retry"


def test_demo_holds_the_spend_when_nothing_is_confirmed():
    second_case = run_demo(quiet=True)[0][1]
    assert second_case.route == "agent_accepted"
    assert json.loads(second_case.row["allocations_json"]) == [] and float(second_case.row["unallocated_budget_usd"]) == 90.0


def test_demo_prices_and_proposes_a_follow_up_test():
    third_case = run_demo(quiet=True)[0][2]
    comparisons = json.loads(third_case.row["comparisons_json"])
    assert [c["status"] for c in comparisons] == ["analyzed", "proposed"]
    assert comparisons[1]["estimated_cost_usd"] == 24.0 and comparisons[1]["fits_budget"] is True


def test_demo_out_works_with_a_space_and_with_an_equals_sign(tmp_path):
    from main import main
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    assert main(["--demo", "--out", str(a)]) == 0
    assert main(["--demo", f"--out={b}"]) == 0
    assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    assert a.read_text(encoding="utf-8").count("\n") == 4          # header + three rows, LF only
    assert "\r" not in a.read_text(encoding="utf-8")


def test_demo_without_out_writes_no_file(tmp_path, monkeypatch):
    from main import main
    monkeypatch.chdir(tmp_path)
    assert main(["--demo"]) == 0
    assert list(tmp_path.iterdir()) == []


def test_demo_warns_about_the_flags_it_ignores(capsys):
    from main import main
    assert main(["--demo", "--mode", "fallback", rid("--cases=case_{1}")]) == 0
    err = capsys.readouterr().err
    assert "warning: --demo ignores --cases, --mode" in err
    assert main(["--demo"]) == 0
    assert capsys.readouterr().err == ""
