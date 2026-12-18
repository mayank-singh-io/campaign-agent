"""Official rule: no hardcoded test labels or file-specific answers. The shipped code (not the tests) must not name a case, delivery or ad id."""
import re
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PATTERN = re.compile(r"""["'](case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test)[_-]\d+["']|\b(case|delivery|scope)_\d{2,}\b""")


def _sources():
    for p in list((CODE / "campaign_agent").rglob("*.py")) + [CODE / "main.py"] + list((CODE / "prompts").rglob("*.md")):
        if "demo" not in p.relative_to(CODE).parts:      # the demo's made-up dataset legitimately names its own made-up ids
            yield p


def test_no_case_or_record_ids_in_shipped_code_or_prompts():
    hits = []
    for p in _sources():
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0] if p.suffix == ".py" else line
            if PATTERN.search(code):
                hits.append(f"{p.relative_to(CODE)}:{n}: {line.strip()[:100]}")
    assert hits == [], "\n".join(hits)
