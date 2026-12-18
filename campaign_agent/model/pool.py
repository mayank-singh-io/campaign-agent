"""Function-calling model access with a pool of free-tier models, a per-model daily budget and an input-hash cache.

One `step` is one model turn. The whole conversation so far (plain JSON dicts, thought signatures included) is the input, and the cache key
covers system prompt version, tool declarations and conversation, not the model name, so a rerun or an offline run costs no call whatever
model answered first. Live calls: each model keeps its own rate gap (12 rpm) and its own daily counter (400 per quota day, reset 08:00 UTC).
"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Protocol

from ..config import Settings
from .cache import ModelCache, make_key
from .client import TRANSIENT_CODES, CacheMiss, QuotaExhausted
from .usage import UsageLedger

NIM_QUOTA_ERRORS = 3         # consecutive 402/429 answers that stop the NIM lane
NIM_REST_SECONDS = 600       # a rate-limited NIM lane rests this long
NIM_RETRY_AFTER = 2700       # a NIM model given up on is tried again after 45 minutes
NIM_MAX_PAUSES = 4           # after this many rests the lane is stopped for the run
NIM_FAILOVER_AFTER = 5       # consecutive failures after which the lane moves to the next NIM model
MAX_TRANSIENT = 8            # consecutive busy/transient answers tolerated per turn (exponential backoff, capped at 90 s)
RESET_HOUR_UTC = 8          # midnight Pacific in December


def quota_day_start(now: datetime | None = None) -> float:
    now = now or datetime.now(UTC)
    start = now.replace(hour=RESET_HOUR_UTC, minute=0, second=0, microsecond=0)
    if now < start:
        start -= timedelta(days=1)
    return start.timestamp()


class ToolBackend(Protocol):
    def step(self, model: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, int, int]:
        """Return (model content as a JSON dict, input tokens, output tokens)."""


class GenaiToolBackend:
    """google-genai function calling. The model answers with function_call parts; we run the tools ourselves (automatic calling is off)."""

    def __init__(self, api_key: str) -> None:
        from google import genai
        self._types = genai.types
        self._client = genai.Client(api_key=api_key)

    def step(self, model: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, int, int]:
        t = self._types
        decls = [t.FunctionDeclaration(name=d["name"], description=d["description"], parameters_json_schema=d["parameters"]) for d in tools]
        cfg = t.GenerateContentConfig(
            system_instruction=system, temperature=0, tools=[t.Tool(function_declarations=decls)],
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            tool_config=t.ToolConfig(function_calling_config=t.FunctionCallingConfig(mode="ANY")))      # ANY: the model must answer with a function call, never free text
        real = [t.Content.model_validate_json(json.dumps(c)) for c in contents]       # base64 signatures decode back to bytes
        resp = self._client.models.generate_content(model=model, contents=real, config=cfg)
        cand = resp.candidates[0].content if resp.candidates and resp.candidates[0].content else None
        content = json.loads(cand.model_dump_json(exclude_none=True)) if cand else {"role": "model", "parts": []}
        u = resp.usage_metadata
        return content, int(u.prompt_token_count or 0) if u else 0, int(u.candidates_token_count or 0) if u else 0


class RoutingBackend:
    """Sends a model id to its provider: ids with a slash (vendor/model) go to NVIDIA NIM, the rest to Gemini. Providers are created on first use."""

    def __init__(self, gemini_key: str | None, nim_key: str | None) -> None:
        self._keys: dict[str, str | None] = {"gemini": gemini_key, "nim": nim_key}
        self._backends: dict[str, ToolBackend] = {}

    def _for(self, model: str) -> ToolBackend:
        kind = "nim" if "/" in model else "gemini"
        if kind not in self._backends:
            key = self._keys[kind]
            if not key:
                raise RuntimeError(f"no API key configured for {kind} (model {model})")
            if kind == "nim":
                from .nim import NimToolBackend
                self._backends[kind] = NimToolBackend(key)
            else:
                self._backends[kind] = GenaiToolBackend(key)
        return self._backends[kind]

    def step(self, model: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, int, int]:
        return self._for(model).step(model, system, tools, contents)


DEFAULT_OVERFLOW_LIMITS = (2.0, 1000)       # requests per minute, calls per quota day (gemma: its token-per-minute limit is the real bound)


class ModelPool:
    def __init__(self, cache: ModelCache, ledger: UsageLedger, settings: Settings, models: list[str],
                 backend: ToolBackend | None = None, daily_per_model: int | None = None, backup: list[str] | None = None,
                 backup_rpm: float = 2.0, backup_daily: int = 1000, limits: dict[str, tuple[float, int]] | None = None,
                 redo_models: list[str] | None = None, max_parallel: dict[str, int] | None = None) -> None:
        self.cache, self.ledger, self.settings, self.models = cache, ledger, settings, list(models)
        self._backend = backend
        self.backup = list(backup or [])          # used only when every primary model is out of quota (own, smaller rate: its token-per-minute limit is low)
        self.backup_rpm, self.backup_daily = backup_rpm, backup_daily
        self.max_parallel = dict(max_parallel or {})      # calls in flight at once per model, so a slow overflow model cannot hold most of the workers
        self._inflight: dict[str, int] = {}
        self._redo_keys: set[str] = set()                  # inputs whose recorded overflow answer is being replaced by a primary answer
        self._streak: dict[str, int] = {}                  # consecutive failures per model
        self._quota_streak: dict[str, int] = {}            # consecutive 402/429 answers per NIM model
        self._failed_over: set[str] = set()                # NIM models given up on this run (the next one in the chain takes over)
        self._failed_at: dict[str, float] = {}             # when each was given up on: after NIM_RETRY_AFTER seconds it is tried again
        self._lane_stopped = False                         # the whole NIM lane is stopped for the rest of the run (payment errors, or rate limits again and again)
        self._resting: dict[str, float] = {}               # a rate-limited NIM model rests until this time, the next model of the chain works meanwhile
        self._pauses: dict[str, int] = {}
        self.events_path = ledger.path.with_name("pool_events.jsonl")
        self.redo_models = set(redo_models or [])      # recorded answers from these models are re-asked of the primary pool (kept if the pool cannot answer)
        self.limits = dict(limits or {})          # per overflow model: (requests per minute, calls per day)
        self.models += [m for m in self.backup if m not in self.models]
        self.daily = daily_per_model or settings.daily_calls
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        self._day: float | None = None
        self._counts: dict[str, int] = {}
        self._exhausted: set[str] = set()
        self._dead: set[str] = set()          # models that returned a non-retryable error this run

    def _get_backend(self) -> ToolBackend:
        if self._backend is None:
            if not self.settings.api_key and not self.settings.nim_key:
                raise RuntimeError("GEMINI_API_KEY is not set (put it in the repo-root .env)")
            self._backend = RoutingBackend(self.settings.api_key, self.settings.nim_key)
        return self._backend

    def _refresh(self) -> None:
        """Per-model live-call counters for the current quota day (rebuilt from the ledger when the day rolls over at 08:00 UTC)."""
        day = quota_day_start()
        if day != self._day:
            self._day = day
            self._counts = {m: 0 for m in self.models}
            for e in self.ledger.events():
                if e.get("model") in self._counts and not e.get("cached") and e.get("ts", 0) >= day:
                    self._counts[e["model"]] += 1
            self._exhausted = set()

    def used_today(self, model: str) -> int:
        with self._lock:
            self._refresh()
            return self._counts.get(model, 0)

    @staticmethod
    def _is_nim(model: str) -> bool:
        return "/" in model

    def _log_event(self, event: str, **data: object) -> None:
        """A pool-level event (failover, lane stop) goes to model_outputs/pool_events.jsonl and to the console."""
        line = {"ts": time.time(), "event": event, **data}
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(line, sort_keys=True) + "\n")
        print(f"POOL {event} {data}", flush=True)

    def _nim_active(self) -> str | None:
        """The one NIM model in use: the first of the chain that has not been given up on. None when the lane is stopped."""
        if self._lane_stopped:
            return None
        now = time.time()
        for m in [m for m in self._failed_over if now - self._failed_at.get(m, now) > NIM_RETRY_AFTER]:
            self._failed_over.discard(m)
            self._pauses[m] = 0
            self._streak[m] = 0
            self._log_event("nim_model_retry", model=m, note="given up on earlier, tried again")
        return next((m for m in self.backup if self._is_nim(m) and m not in self._failed_over and self._resting.get(m, 0.0) <= now), None)

    def _release(self, model: str) -> None:
        with self._lock:
            self._inflight[model] = max(0, self._inflight.get(model, 0) - 1)

    def _limit(self, model: str) -> tuple[float, int]:
        if model in self.limits:
            return self.limits[model]
        return (self.backup_rpm, self.backup_daily) if model in self.backup else (self.settings.rpm, self.daily)

    def _reserve(self) -> tuple[str, float] | None:
        """Pick the model that has rested longest among those with budget left, book its next call slot (rate limit) and count the call."""
        with self._lock:
            self._refresh()
            ok = lambda m: m not in self._dead and m not in self._exhausted and self._counts[m] < self._limit(m)[1]
            nim = self._nim_active()
            overflow = [m for m in self.backup if ok(m) and (not self._is_nim(m) or m == nim)]
            usable = [m for m in self.models if m not in self.backup and ok(m)] or overflow
            if not usable:
                raise QuotaExhausted("every model in the pool has used its daily budget or failed")
            live = [m for m in usable if self._inflight.get(m, 0) < self.max_parallel.get(m, 10 ** 6)]
            if not live:
                return None                      # every usable model is at its parallel limit: the caller waits a moment
            model = min(live, key=lambda m: (self._last.get(m, 0.0), self._counts[m]))
            gap = 60.0 / self._limit(model)[0]
            slot = max(time.time(), self._last.get(model, 0.0) + gap)
            self._last[model] = slot
            self._counts[model] += 1
            self._inflight[model] = self._inflight.get(model, 0) + 1
            return model, slot

    def _hit(self, purpose: str, key: str, hit: dict) -> tuple[dict, str, bool]:
        self.ledger.append(purpose=purpose, key=key, model=hit.get("model", "?"), cached=True, input_tokens=0, output_tokens=0)
        return hit["response"], hit.get("model", "cache"), True

    def _on_failure(self, e: Exception, purpose: str, key: str, model: str) -> bool:
        """Book a failed call and update the model's standing. Returns True when the failure is transient (busy service, per-minute limit)."""
        code = getattr(e, "code", None) or getattr(e, "status_code", None)
        self.ledger.append(purpose=purpose, key=key, model=model, cached=False, failed=True, error=type(e).__name__[:60],
                           status=code, detail=str(e)[:200], input_tokens=0, output_tokens=0)
        if self._is_nim(model):
            return self._on_nim_failure(model, code, str(e))
        with self._lock:
            self._streak[model] = self._streak.get(model, 0) + 1
            if code == 429 and model not in self.backup:
                self._exhausted.add(model)           # a quota error ends a primary model for the quota day
            elif code is not None and code not in TRANSIENT_CODES:
                self._dead.add(model)
        return code is None or code in TRANSIENT_CODES

    def _on_nim_failure(self, model: str, code: int | None, message: str = "") -> bool:
        """Repeated 402/429 answers stop the whole NIM lane; repeated other failures hand the lane to the next model of the chain."""
        unavailable = code in (400, 404, 422, 503) and re.search(r"DEGRADED|cannot be invoked|not found|unavailable", message, re.I)
        if unavailable:
            code = 429                                       # the deployment is down: treat it like a rate limit, rest the model and let the next one of the chain work
        if code in (400, 422):
            return False                                     # this one request is refused; it says nothing about the model, so it never counts toward a failover
        with self._lock:
            self._streak[model] = self._streak.get(model, 0) + 1
            if code in (402, 429):
                self._quota_streak[model] = self._quota_streak.get(model, 0) + 1
                if self._quota_streak[model] >= NIM_QUOTA_ERRORS and not self._lane_stopped and self._resting.get(model, 0.0) <= time.time():
                    self._pauses[model] = self._pauses.get(model, 0) + 1
                    if code == 402:
                        self._lane_stopped = True
                        self._log_event("nim_lane_stopped", model=model, status=code, note="payment/quota error; remaining cases go to gemma, or wait for the flash-lite reset")
                    elif self._pauses[model] >= NIM_MAX_PAUSES:
                        self._failed_over.add(model)
                        self._failed_at[model] = time.time()
                        self._log_event("nim_failover", failed=model, status=code, next=self._nim_active(), note="rate-limited again and again")
                    else:      # a rate limit passes: this model rests, the next one of the chain takes over, then it is tried again
                        self._resting[model] = time.time() + NIM_REST_SECONDS
                        self._quota_streak[model] = 0
                        self._log_event("nim_model_resting", model=model, status=code, rest_seconds=NIM_REST_SECONDS, pauses=self._pauses[model], next=self._nim_active())
                return True
            if self._streak[model] >= NIM_FAILOVER_AFTER and model not in self._failed_over:
                self._failed_over.add(model)
                self._failed_at[model] = time.time()
                nxt = self._nim_active()
                self._log_event("nim_failover", failed=model, status=code, next=nxt)
            return code is None or code in TRANSIENT_CODES

    def _record(self, purpose: str, version: str, key: str, model: str, content: dict, tin: int, tout: int) -> None:
        with self._lock:
            self._streak[model] = 0
            self._quota_streak[model] = 0
        self.cache.put(key, {"key": key, "purpose": purpose, "model": model, "prompt_version": version,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "usage": {"input_tokens": tin, "output_tokens": tout}, "response": content}, overwrite=key in self._redo_keys)
        self.ledger.append(purpose=purpose, key=key, model=model, cached=False, input_tokens=tin, output_tokens=tout)

    def _live(self, purpose: str, version: str, key: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, str]:
        """Ask the pool until a model answers. Busy-service answers back off and are retried; a pool with nothing left raises."""
        err: Exception | None = None
        transient = attempts = 0
        while attempts < len(self.models) + 4 and transient < MAX_TRANSIENT:
            try:
                booked = self._reserve()
            except QuotaExhausted as e:
                err = e
                break
            if booked is None:
                time.sleep(0.5)
                continue
            model, slot = booked
            time.sleep(max(0.0, slot - time.time()))
            try:
                content, tin, tout = self._get_backend().step(model, system, tools, contents)
                self._release(model)
            except Exception as e:
                self._release(model)
                err = e
                if self._on_failure(e, purpose, key, model):
                    transient += 1                   # back off and keep going, do not burn the case
                    time.sleep(min(5 * 2 ** min(transient, 5), 90))
                else:
                    attempts += 1
                continue
            self._record(purpose, version, key, model, content, tin, tout)
            return content, model
        raise err if err else QuotaExhausted("no model answered")

    def step(self, purpose: str, version: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, str, bool]:
        """One turn. Returns (model content, model that answered or 'cache', cached?). Safe to call from several threads."""
        key = make_key(version, system, tools, contents)
        hit = self.cache.get(key)
        stale = None
        if hit is not None and hit.get("model") in self.redo_models and not self.settings.offline:
            stale, hit = hit, None
            self._redo_keys.add(key)
        if hit is not None:
            return self._hit(purpose, key, hit)
        if self.settings.offline:
            raise CacheMiss(f"offline mode and no cached turn for {purpose} ({key[:12]})")
        try:
            content, model = self._live(purpose, version, key, system, tools, contents)
        except Exception:
            if stale is not None:                    # the primaries could not answer: the recorded overflow answer stands
                return self._hit(purpose, key, stale)
            raise
        return content, model, False
