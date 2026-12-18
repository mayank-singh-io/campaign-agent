"""List functions in the shipped code that lack parameter or return annotations (rubric: type hints on functions)."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def missing(path: Path) -> list[str]:
    out = []
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a for a in n.args.args + n.args.kwonlyargs if a.arg not in ("self", "cls")]
            if n.returns is None or any(a.annotation is None for a in args):
                out.append(f"{path.relative_to(ROOT)}:{n.lineno} {n.name}")
    return out


def main() -> int:
    files = list((ROOT / "campaign_agent").rglob("*.py")) + [ROOT / "main.py"] + list((ROOT / "evaluation").glob("*.py"))
    bad = [m for f in files for m in missing(f)]
    print("\n".join(bad) or "all functions annotated")
    print(len(bad), "functions without full annotations")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
