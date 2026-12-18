"""NVIDIA NIM (OpenAI-compatible chat completions) as an overflow provider for the same agent loop.

The loop speaks Gemini-style content dicts (parts with text, function_call, function_response). This module converts them to chat messages with
tool calls and converts the answer back, so the prompt, the tool declarations and the guardrails stay exactly the same and the cache key is shared.
The key is read from the environment by the caller and is never logged or printed.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

BASE_URL = "https://integrate.api.nvidia.com/v1"


class NimError(RuntimeError):
    """An HTTP failure; `code` is the status (503 and 429 are retried by the pool)."""

    def __init__(self, code: int | None, message: str) -> None:
        super().__init__(message)
        self.code = code


def to_messages(system: str, contents: list[dict]) -> list[dict]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
    open_calls: list[tuple[str, str]] = []          # (call id, tool name) not yet answered, in order
    n = 0
    for c in contents:
        parts = c.get("parts") or []
        if c.get("role") == "model":
            calls = []
            for p in parts:
                fc = p.get("function_call")
                if fc:
                    n += 1
                    cid = f"call_{n}"
                    open_calls.append((cid, fc["name"]))
                    calls.append({"id": cid, "type": "function", "function": {"name": fc["name"], "arguments": json.dumps(fc.get("args") or {})}})
            text = " ".join(p["text"] for p in parts if p.get("text") and not p.get("thought"))
            msg: dict[str, Any] = {"role": "assistant", "content": text or (None if calls else "(no output)")}      # the API refuses an assistant turn with neither text nor calls
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
            continue
        for p in parts:
            fr = p.get("function_response")
            if fr:
                idx = next((i for i, (_, name) in enumerate(open_calls) if name == fr["name"]), 0) if open_calls else None
                cid = open_calls.pop(idx)[0] if idx is not None else "call_0"
                msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(fr.get("response"), ensure_ascii=False, default=str)})
            elif p.get("text"):
                msgs.append({"role": "user", "content": p["text"]})
    return msgs


def to_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": d["name"], "description": d["description"], "parameters": d["parameters"]}} for d in tools]


def from_response(body: dict) -> tuple[dict, int, int]:
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    parts: list[dict] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsed_arguments": str(fn.get("arguments"))[:500]}
        parts.append({"function_call": {"name": fn.get("name", ""), "args": args if isinstance(args, dict) else {}}})
    if not parts and msg.get("content"):
        parts.append({"text": str(msg["content"])})
    u = body.get("usage") or {}
    return {"role": "model", "parts": parts}, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


class NimToolBackend:
    def __init__(self, api_key: str, base_url: str = BASE_URL, timeout: float = 180.0) -> None:
        self._key, self._url, self._timeout = api_key, base_url.rstrip("/"), timeout

    def _post(self, path: str, payload: dict | None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(f"{self._url}{path}", data=data, method="POST" if data else "GET",
                                     headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise NimError(e.code, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise NimError(None, f"{type(e).__name__}") from None

    def list_models(self) -> list[str]:
        return sorted(m.get("id", "") for m in self._post("/models", None).get("data", []))

    def step(self, model: str, system: str, tools: list[dict], contents: list[dict]) -> tuple[dict, int, int]:
        payload = {"model": model, "messages": to_messages(system, contents), "tools": to_tools(tools), "tool_choice": "required",
                   "temperature": 0, "max_tokens": 4096}
        body = self._post("/chat/completions", payload)
        choice = (body.get("choices") or [{}])[0]
        if not (choice.get("message") or {}).get("tool_calls") and not (choice.get("message") or {}).get("content") and choice.get("finish_reason") == "length":
            body = self._post("/chat/completions", dict(payload, max_tokens=16000))      # a reasoning model that ran out of tokens before answering: ask again with room to think
        return from_response(body)


class NimVisionBackend(NimToolBackend):
    """The vision sub-agent's backend on NIM: one user message with the pictures as data URIs and the JSON schema in the prompt (the same Backend shape as the Gemini one)."""

    def generate(self, model: str, prompt: str, images: list[tuple[str, bytes]], schema: dict | None) -> tuple[str, int, int]:
        import base64
        parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"}} for mime, data in images]
        text = prompt + ("\n\nReply with only a JSON object that follows this JSON schema:\n" + json.dumps(schema) if schema else "")
        parts.append({"type": "text", "text": text})
        body = self._post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": parts}], "temperature": 0, "max_tokens": 1024})
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        u = body.get("usage") or {}
        return _json_text(str(msg.get("content") or "")), int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


def _json_text(text: str) -> str:
    """The JSON object inside a model reply (models sometimes wrap it in a code fence or add a sentence)."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text
