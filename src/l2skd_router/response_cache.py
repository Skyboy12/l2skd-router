"""Thread-safe LRU + TTL deterministic response cache for Embeddings, Decisions, and opt-in Chat."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple


class ResponseCache:
    """In-memory LRU + TTL cache keyed by canonical SHA-256 JSON."""

    def __init__(self, max_entries: int = 1024) -> None:
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, Tuple[Any, float]]" = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(namespace: str, payload: Any) -> str:
        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        digest = hashlib.sha256(f"{namespace}:{serialized}".encode("utf-8")).hexdigest()
        return f"{namespace}:{digest[:32]}"

    def get(self, key: str, now_ts: Optional[float] = None) -> Optional[Any]:
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self._misses += 1
                return None
            value, expires_at = entry
            if expires_at <= ts:
                self._store.pop(key, None)
                self._misses += 1
                return None
            self._store.move_to_end(key)
            self._hits += 1
            return value

    def set(
        self,
        key: str,
        value: Any,
        ttl_seconds: int = 3600,
        now_ts: Optional[float] = None,
    ) -> None:
        if ttl_seconds <= 0:
            return
        ts = now_ts if now_ts is not None else time.time()
        expires_at = ts + int(ttl_seconds)
        with self._lock:
            if key in self._store:
                self._store.pop(key, None)
            self._store[key] = (value, expires_at)
            # Prune expired entries lazily when full
            if len(self._store) > self.max_entries:
                expired = [k for k, (_, exp) in self._store.items() if exp <= ts]
                for k in expired:
                    self._store.pop(k, None)
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            count = len(self._store)
            self._store.clear()
            return count

    def stats(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            expired = [k for k, (_, exp) in self._store.items() if exp <= ts]
            for k in expired:
                self._store.pop(k, None)
            total = self._hits + self._misses
            return {
                "entries": len(self._store),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate": round((self._hits / total) * 100.0, 2) if total else 0.0,
            }
