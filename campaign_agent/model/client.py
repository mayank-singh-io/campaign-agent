"""The single door to the model. Every call is cached by input hash; a cache hit costs nothing and is logged."""
from __future__ import annotations

import json
import time
from typing import Protocol

from ..config import Settings
from .cache import ModelCache, make_key, sha256_bytes
from .usage import UsageLedger

TRANSIENT_CODES = {429, 500, 502, 503, 504}


class CacheMiss(RuntimeError):
    """Offline mode and the answer is not in the cache."""


class QuotaExhausted(RuntimeError):
    """The configured daily call budget is used up. Re-run later; everything done so far is cached."""


class Backend(Protocol):
    def generate(self, model: str, prompt: str, images: list[tuple[str, bytes]], schema: dict | None) -> tuple[str, int, int]:
        """Return (text, input_tokens, output_tokens)."""


class FakeBackend:
    """Offline stand-in used by tests and `--check`."""

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, model: str, prompt: str, images: list[tuple[str, bytes]], schema: dict | None) -> tuple[str, int, int]:
        self.calls += 1
        return json.dumps({"echo": prompt, "images": len(images)}), len(prompt.split()), 5


class GenaiBackend:
    """Real Gemini backend (google-genai). Imported lazily so offline runs never need the package."""

    def __init__(self, api_key: str) -> None:
        from google import genai

        self._genai = genai
        self._client = genai.Client(api_key=api_key)

    def generate(self, model: str, prompt: str, images: list[tuple[str, bytes]], schema: dict | None) -> tuple[str, int, int]:
        types = self._genai.types
        parts = [types.Part.from_bytes(data=data, mime_type=mime) for mime, data in images] + [prompt]
        cfg = {"temperature": 0, "response_mime_type": "application/json"}
        if schema:
            cfg["response_json_schema"] = schema
        resp = self._client.models.generate_content(model=model, contents=parts, config=types.GenerateContentConfig(**cfg))
        u = resp.usage_metadata
        return resp.text or "", int(u.prompt_token_count or 0) if u else 0, int(u.candidates_token_count or 0) if u else 0


class CachedModel:
    def __init__(self, cache: ModelCache, ledger: UsageLedger, settings: Settings, backend: Backend | None = None) -> None:
        self.cache, self.ledger, self.settings = cache, ledger, settings
        self._backend = backend
        self._last_live = 0.0

    def _get_backend(self) -> Backend:
        if self._backend is None:
            if not self.settings.api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (put it in the repo-root .env)")
            self._backend = GenaiBackend(self.settings.api_key)
        return self._backend

    def call(self, purpose: str, model: str, prompt_version: str, prompt: str,
             images: list[tuple[str, bytes]] | None = None, schema: dict | None = None,
             retries: int = 4) -> dict | str:
        """Return the parsed JSON answer (or raw text if it is not JSON). One live call per unique input, ever."""
        images = images or []
        key = make_key(model, prompt_version, prompt, schema, [sha256_bytes(d) + m for m, d in images])
        hit = self.cache.get(key)
        if hit is not None:
            self.ledger.append(purpose=purpose, key=key, model=model, cached=True, input_tokens=0, output_tokens=0)
            return hit["response"]
        if self.settings.offline:
            raise CacheMiss(f"offline mode and no cached answer for {purpose} ({key[:12]})")
        if self.ledger.live_calls_since(24 * 3600) >= self.settings.daily_calls:
            raise QuotaExhausted(f"daily budget of {self.settings.daily_calls} live calls reached")
        backend = self._get_backend()
        for attempt in range(retries + 1):
            wait = 60.0 / self.settings.rpm - (time.time() - self._last_live)
            if wait > 0:
                time.sleep(wait)
            self._last_live = time.time()
            try:
                text, tin, tout = backend.generate(model, prompt, images, schema)
                break
            except Exception as e:  # log every failure; retry only transient ones (rate limit, 5xx, network), never 400/403/404
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                self.ledger.append(purpose=purpose, key=key, model=model, cached=False, failed=True, error=type(e).__name__[:60],
                                   status=code, input_tokens=0, output_tokens=0)
                if attempt == retries or (code is not None and code not in TRANSIENT_CODES):
                    raise
                time.sleep(min(60, 2 ** attempt * 5))
        try:
            response: dict | str = json.loads(text)
        except (TypeError, ValueError):
            response = text
        self.cache.put(key, {"key": key, "purpose": purpose, "model": model, "prompt_version": prompt_version,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "usage": {"input_tokens": tin, "output_tokens": tout}, "response": response})
        self.ledger.append(purpose=purpose, key=key, model=model, cached=False, input_tokens=tin, output_tokens=tout)
        return response
