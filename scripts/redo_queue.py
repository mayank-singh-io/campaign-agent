"""Cases to redo on the primary (flash-lite) pool after the quota reset: fallbacks, FAIL and WARN verdicts of the last evaluation, worst first.

  python scripts/redo_queue.py [--eval evaluation/evaluation.md]      # comma separated case ids, worst first

Order: fallback_quota (never answered), fallback_max_turns, fallback_guardrail (other fallback routes after them), then the remaining FAIL cases, then cases whose focused
vision call failed, then WARN by number of notes (most first). PASS cases are never redone.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign_agent.config import CODE_DIR  # noqa: E402

FALLBACK_ORDER = {"fallback_quota": 0, "fallback_max_turns": 1, "fallback_guardrail": 2}


def queue(text: str) -> list[str]:
    ranked = []
    for block in re.split(r"\n## (?=case_\d+: )", text)[1:]:
        head, *lines = block.splitlines()
        cid, verdict = head.split(": ")
        route = re.search(r"route (\w+)", "\n".join(lines))
        fallback = bool(route and route.group(1).startswith("fallback"))
        notes = sum(1 for l in lines if l.startswith("- ["))
        vision = any("focused vision call failed" in l for l in lines)
        if verdict.strip() == "PASS" and not fallback and not vision:
            continue
        rank = FALLBACK_ORDER.get(route.group(1) if route else "", 3) if fallback else 4 if verdict.strip() == "FAIL" else 5 if vision else 6
        ranked.append((rank, -notes, cid))
    return [c for _, _, c in sorted(ranked, key=lambda r: (r[0], r[1], int(r[2].split("_")[1])))]


def pinned() -> list[str]:
    """Cases to redo first whatever their verdict, one id per line in evaluation/redo_first.txt (# starts a comment)."""
    p = CODE_DIR / "evaluation" / "redo_first.txt"
    if not p.exists():
        return []
    ids = [l.split("#")[0].strip() for l in p.read_text(encoding="utf-8").splitlines() if l.split("#")[0].strip()]
    return list(dict.fromkeys(ids))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    a = ap.parse_args()
    rest = queue(Path(a.eval).read_text(encoding="utf-8"))
    first = pinned()
    print(",".join(first + [c for c in rest if c not in first]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
