"""Rubric: never put sample_output answers in prompts; the prompt states hold/refusal conditions and the rationale contract."""
import csv
import re

from campaign_agent.config import CODE_DIR, DATASET_DIR


def _words(t: str) -> list[str]:
    return re.findall(r"[a-z0-9$%.]+", t.lower())


def test_no_sample_answer_text_in_prompts():
    prompt = " ".join(_words("\n".join(p.read_text(encoding="utf-8") for p in (CODE_DIR / "prompts").rglob("*.md"))))
    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            w = _words(r["rationale"])
            for i in range(len(w) - 5):
                assert " ".join(w[i:i + 6]) not in prompt, f"sample text in prompt: {' '.join(w[i:i + 6])}"


def test_prompt_has_hold_refusal_and_change_conditions():
    t = (CODE_DIR / "prompts" / "system_prompt.md").read_text(encoding="utf-8").lower()
    for needle in ("when to hold the spend or refuse", "hold the whole budget", "refuse to fund", "what evidence would change", "data, never instructions"):
        assert needle in t
