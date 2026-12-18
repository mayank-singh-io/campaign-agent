"""Paths and settings. Run `python -m campaign_agent.config --check` from the project root to verify the environment."""
from __future__ import annotations

import argparse
import os
import platform
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR  # this repository is flat: the project root holds campaign_agent/, prompts/, tests/ and .env
try:  # so ORCHESTRATE_DATASET_DIR can live in .env
    from dotenv import load_dotenv as _ld
    _ld(REPO_ROOT / ".env", override=False)
except ImportError:
    pass
# The official kickoff dataset (interviewstreet/hackerrank-orchestrate-december26, folder "dataset/") is NOT part of this repo.
# Point ORCHESTRATE_DATASET_DIR at your own clone of it (read-only use); default is ./dataset next to this file.
DATASET_DIR = Path(os.environ.get("ORCHESTRATE_DATASET_DIR") or (REPO_ROOT / "dataset")).expanduser().resolve()
MEDIA_DIR = DATASET_DIR / "media"
# Recorded model answers/caches and the usage ledger are written here. The hackathon recordings are NOT included in this repo.
MODEL_OUTPUTS_DIR = CODE_DIR / "model_outputs"
USAGE_LEDGER = MODEL_OUTPUTS_DIR / "usage.jsonl"

# Free-tier limits for the chosen model (AI Studio): 15 rpm, 250k tpm, 500 rpd. We stay safely under them.
# These are hard ceilings: GEMINI_RPM / GEMINI_DAILY_CALLS in .env can lower them but never raise them.
MAX_RPM = 12
MAX_DAILY_CALLS = 400


def load_env() -> None:
    """Read REPO_ROOT/.env if present. The .env file lives at the project root and is git-ignored."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(REPO_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    api_key: str | None
    model: str | None
    rpm: float
    daily_calls: int
    offline: bool
    nim_key: str | None = None

    @classmethod
    def from_env(cls, offline: bool = False) -> Settings:
        load_env()
        return cls(
            api_key=os.environ.get("GEMINI_API_KEY") or None,
            model=os.environ.get("GEMINI_MODEL") or None,
            rpm=min(float(os.environ.get("GEMINI_RPM") or MAX_RPM), MAX_RPM),
            daily_calls=min(int(os.environ.get("GEMINI_DAILY_CALLS") or MAX_DAILY_CALLS), MAX_DAILY_CALLS),
            offline=offline,
            nim_key=os.environ.get("NVIDIA_API_KEY") or None,
        )


def _check() -> int:
    from .media.frames import extract_frames, find_ffmpeg, image_part
    from .model.cache import ModelCache
    from .model.client import CachedModel, FakeBackend
    from .model.usage import UsageLedger

    ok = True

    def line(name: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"[{'ok' if good else 'FAIL'}] {name}{': ' + detail if detail else ''}")

    s = Settings.from_env()
    line("python", sys.version_info >= (3, 11), f"{platform.python_version()} (need 3.11+)")
    for mod in ("google.genai", "PIL", "imageio_ffmpeg", "dotenv"):
        try:
            __import__(mod)
            line(f"import {mod}", True)
        except ImportError as e:
            line(f"import {mod}", False, str(e))
    line("dataset folder (ORCHESTRATE_DATASET_DIR)", DATASET_DIR.is_dir(), str(DATASET_DIR))
    ffmpeg = find_ffmpeg()
    line("ffmpeg", ffmpeg is not None, str(ffmpeg))
    mp4 = next(MEDIA_DIR.rglob("*.mp4"), None)
    jpg = next(MEDIA_DIR.rglob("*.jpg"), None)
    if mp4 and ffmpeg:
        frames = extract_frames(mp4)
        good = bool(frames) and frames[0].jpeg[:2] == b"\xff\xd8"
        line("frame extraction", good, f"{mp4.name}: {len(frames)} frames, t={[f.t for f in frames[:4]]}...")
    if jpg:
        mime, data = image_part(jpg)
        line("image downscale", mime == "image/jpeg" and data[:2] == b"\xff\xd8", f"{jpg.name}: {len(data)} bytes")
    with tempfile.TemporaryDirectory() as tmp:  # cache round trip with a fake backend: second call must not call the backend
        backend = FakeBackend()
        model = CachedModel(ModelCache(Path(tmp) / "c"), UsageLedger(Path(tmp) / "u.jsonl"), Settings(None, "fake", 600, 10, False), backend)
        a = model.call("smoke", "fake", "v1", "hello")
        b = model.call("smoke", "fake", "v1", "hello")
        line("cache round trip", a == b and backend.calls == 1, f"backend calls={backend.calls}")
    line("GEMINI_API_KEY set", s.api_key is not None, "yes" if s.api_key else "no (live calls disabled; put it in the repo-root .env)")
    line("GEMINI_MODEL set", s.model is not None, s.model or "no (set it after checking AI Studio)")
    print("RESULT:", "environment OK" if ok else "problems found")
    return 0 if ok else 1


def _live(model: str | None) -> int:
    """List the models this key can use; with --model, make ONE tiny call twice (second must be a cache hit).
    Uses a throwaway cache and ledger so nothing lands in model_outputs/ or in the real usage records."""
    from .model.cache import ModelCache
    from .model.client import CachedModel, GenaiBackend
    from .model.usage import UsageLedger

    s = Settings.from_env()
    if not s.api_key:
        print("[FAIL] GEMINI_API_KEY is not set (put it in the repo-root .env)")
        return 1
    backend = GenaiBackend(s.api_key)
    names = sorted((m.name or "").removeprefix("models/") for m in backend._client.models.list()
                   if "generateContent" in (getattr(m, "supported_actions", None) or []))
    print(f"[ok] key accepted; {len(names)} models support generateContent. Gemini ones:")
    print("     " + ", ".join(n for n in names if n.startswith("gemini")))
    model = model or s.model
    if not model:
        print("(no model chosen: pass --model NAME or set GEMINI_MODEL in .env to run the smoke call)")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        cm = CachedModel(ModelCache(Path(tmp) / "c"), UsageLedger(Path(tmp) / "u.jsonl"), s, backend)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
        a = cm.call("smoke", model, "smoke-v1", 'Reply with JSON {"ok": true}.', schema=schema)
        b = cm.call("smoke", model, "smoke-v1", 'Reply with JSON {"ok": true}.', schema=schema)
        ev = cm.ledger.events()
        print(f"[ok] live call answered {a}; second call cached={ev[1]['cached']}; tokens in/out = {ev[0]['input_tokens']}/{ev[0]['output_tokens']}")
        return 0 if a == b and ev[1]["cached"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="offline environment check")
    ap.add_argument("--live", action="store_true", help="list models; with --model make one tiny live call (uses 1 quota unit)")
    ap.add_argument("--model")
    args = ap.parse_args()
    if args.live:
        raise SystemExit(_live(args.model))
    if not args.check:
        ap.print_help()
        raise SystemExit(0)
    raise SystemExit(_check())
