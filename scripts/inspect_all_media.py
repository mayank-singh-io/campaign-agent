"""Describe every media file with the model pool. Resumable: files already described are skipped.

  python scripts/inspect_all_media.py --models gemini-3.5-flash-lite,gemini-3.1-flash-lite [--limit N] [--dry-run]

Round-robins the models. Each call goes through CachedModel, so the rpm ceiling (12) and the daily call budget of config.py apply.
Stops cleanly when the budget is used up or a model reports its daily quota; run it again later to continue.
"""
import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign_agent.config import MODEL_OUTPUTS_DIR, USAGE_LEDGER, Settings  # noqa: E402
from campaign_agent.media.inspect import INDEX_DIR, all_media_files, describe_media, load_description  # noqa: E402
from campaign_agent.model.cache import ModelCache  # noqa: E402
from campaign_agent.model.client import CachedModel, QuotaExhausted  # noqa: E402
from campaign_agent.model.usage import UsageLedger  # noqa: E402


def run(models: list[str], limit: int | None, dry_run: bool, model: CachedModel | None = None, files=None, index_dir=INDEX_DIR) -> dict:
    files = files if files is not None else all_media_files()
    todo = [f for f in files if load_description(f, index_dir) is None]
    stats: dict[str, Any] = {"total": len(files), "already": len(files) - len(todo), "done": 0, "failed": 0, "stopped": ""}
    if dry_run:
        stats["stopped"] = "dry run"
        return stats
    if model is None:
        model = CachedModel(ModelCache(MODEL_OUTPUTS_DIR / "cache"), UsageLedger(USAGE_LEDGER), Settings.from_env())
    alive = list(models)
    i = 0
    for f in todo:
        if limit is not None and stats["done"] >= limit:
            stats["stopped"] = "limit"
            break
        if not alive:
            stats["stopped"] = "all models out of quota"
            break
        name = alive[i % len(alive)]
        i += 1
        try:
            describe_media(model, f, name, index_dir)
            stats["done"] += 1
            print(f"ok   {name:24s} {f.parent.name}/{f.name}", flush=True)
        except QuotaExhausted as e:
            stats["stopped"] = f"daily budget: {e}"
            break
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if code == 429:
                alive.remove(name)       # this model has no quota left today; carry on with the others
                print(f"quota {name}: dropped from the pool", flush=True)
            else:
                stats["failed"] += 1
                print(f"FAIL {name:24s} {f.name}: {type(e).__name__}: {str(e)[:120]}", flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    s = run([m.strip() for m in a.models.split(",") if m.strip()], a.limit, a.dry_run)
    have = s["already"] + s["done"]
    print(f"described {have}/{s['total']} (this run: {s['done']}, failed: {s['failed']}); {s['stopped'] or 'finished'}")
