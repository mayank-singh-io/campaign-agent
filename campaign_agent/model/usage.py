"""Append-only usage ledger (JSON lines). usage_report.md is built from this file in a later milestone."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

_LOCK = threading.Lock()


class UsageLedger:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, **event) -> None:
        event.setdefault("ts", time.time())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

    def events(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for x in self.path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(x)) if x.strip() else None
            except json.JSONDecodeError:       # a line torn by two processes writing at once is skipped, never fatal
                continue
        return out

    def live_calls_since(self, seconds: float) -> int:
        """Live (non-cached, successful or failed) calls in the last `seconds`. Used for the daily budget."""
        cutoff = time.time() - seconds
        return sum(1 for e in self.events() if not e.get("cached") and e.get("ts", 0) >= cutoff)
