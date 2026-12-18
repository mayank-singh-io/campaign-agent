"""On-disk cache of model answers: one JSON file per unique input, written once and never overwritten."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def make_key(*parts) -> str:
    """Stable sha256 over JSON-serializable parts (model name, prompt version, prompt text, file hashes, schema...)."""
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ModelCache:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        p = self._path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def put(self, key: str, record: dict, overwrite: bool = False) -> bool:
        """Write the record unless it already exists (a redo passes overwrite=True). Returns True if written."""
        p = self._path(key)
        if p.exists() and not overwrite:
            return False
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, p)  # atomic: a crash never leaves a half-written entry
        return True

    def __len__(self) -> int:
        return sum(1 for _ in self.root.rglob("*.json")) if self.root.exists() else 0


class LayeredCache:
    """Writes go to `own`. Reads look in `own` first, then in `reuse` (read-only), accepting a reused answer only if the model that gave it is `accept_model`."""

    def __init__(self, own: ModelCache, reuse: ModelCache | None = None, accept_model: str | None = None) -> None:
        self.own, self.reuse, self.accept_model = own, reuse, accept_model

    def get(self, key: str) -> dict | None:
        hit = self.own.get(key)
        if hit is not None or self.reuse is None:
            return hit
        other = self.reuse.get(key)
        return other if other is not None and other.get("model") == self.accept_model else None

    def put(self, key: str, record: dict, overwrite: bool = False) -> bool:
        return self.own.put(key, record, overwrite)
