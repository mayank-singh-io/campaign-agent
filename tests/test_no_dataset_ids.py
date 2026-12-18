"""No tracked file may contain an id written the way the official dataset writes its ids (a known prefix, an underscore or hyphen, then digits).

Made-up ids used by the demo and by unit tests are written `ad_{1}` and resolved at run time (see campaign_agent/ids.py), so this repository
never contains a literal dataset-style id. The one exception is the frozen system prompt: its made-up style example names two ids, and the
prompt cannot change without a new prompt version (tests/test_variant_frozen.py), so exactly those two ids in the two prompt files are allowed.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIXES = "campaign|case|scope|delivery|ad-limit|ad|outcome-report|secondary-report|ab-test|video-segment|arm|comparison"
ID = re.compile(rf"(?<![\w-])(?:{PREFIXES})[_-]\d+(?!\w)")
PROMPTS = ("prompts/system_prompt.md", "prompts/system_prompt_planfirst.md")
ALLOWED = {(name, "ad_" + number) for name in PROMPTS for number in ("90", "91")}      # written in two pieces so this file has no literal id
SKIP_DIRS = {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
        files = [ROOT / name for name in out.split("\0") if name]
        if files:
            return files
    except (OSError, subprocess.CalledProcessError):
        pass
    return [p for p in ROOT.rglob("*") if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts)]


def hits() -> list[str]:
    found = []
    for path in tracked_files():
        if not path.is_file():
            continue                         # listed by git but deleted in the working tree
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue                         # binary file
        rel = path.relative_to(ROOT).as_posix()
        for n, line in enumerate(text.split("\n"), 1):
            for m in ID.finditer(line):
                if (rel, m.group(0)) not in ALLOWED:
                    found.append(f"{rel}:{n}: {m.group(0)}")
    return found


def test_no_dataset_style_ids_in_any_tracked_file():
    assert hits() == []


def test_the_pattern_catches_what_it_should():
    for prefix, number in (("case", "12"), ("scope", "1234"), ("ad-limit", "7"), ("outcome-report", "3"), ("delivery", "45"), ("ad", "9"), ("ab-test", "2"), ("campaign", "01")):
        assert ID.search(f"Use {prefix}_{number} in"), prefix          # a prefix, an underscore and digits
        assert ID.search(f"x {prefix}-{number}"), prefix
        assert not ID.search(f"{prefix}_{{{number}}}"), prefix         # the braced spelling used in files
    for fine in ("case_id", "ad_variant_id", "scope_<n>", "upload_1", "head_2", "delivery_report", "arm_a"):
        assert not ID.search(fine), fine


def test_the_only_allowed_exceptions_are_in_the_frozen_prompts():
    assert {name for name, _ in ALLOWED} == {"prompts/system_prompt.md", "prompts/system_prompt_planfirst.md"}
    for name, token in ALLOWED:
        assert token in (ROOT / name).read_text(encoding="utf-8")
