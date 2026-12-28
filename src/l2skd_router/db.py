"""SQLite persistence layer for keys, quota windows, cooldowns, logs, and settings."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


def current_pacific_day(ts: Optional[float] = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=PACIFIC_TZ)
    return dt.strftime("%Y-%m-%d")


def next_pacific_midnight_ts(ts: Optional[float] = None) -> float:
    now = datetime.fromtimestamp(ts if ts is not None else time.time(), tz=PACIFIC_TZ)
    tomorrow = now.date().toordinal() + 1
    next_date = datetime.fromordinal(tomorrow).replace(
        hour=0, minute=0, second=5, microsecond=0, tzinfo=PACIFIC_TZ
    )
    return next_date.timestamp()


def mask_key(api_key: str) -> str:
    if len(api_key) <= 10:
        return "***"
    return f"{api_key[:6]}...{api_key[-4:]}"


def key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


@dataclass
class KeyRecord:
    id: int
    label: str
    api_key: str
    enabled: bool
    created_at: float
    last_error: Optional[str]
    total_requests: int
    total_errors: int

    def public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "masked_key": mask_key(self.api_key),
            "enabled": self.enabled,
            "created_at": self.created_at,
            "last_error": self.last_error,
            "total_requests": self.total_requests,
            "total_errors": self.total_errors,
        }


class RouterDB:
    """Thread-safe SQLite repository using WAL mode."""

    def __init__(self, db_path: str = "./data/router.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fingerprint TEXT UNIQUE NOT NULL,
                    label TEXT NOT NULL,
                    api_key TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    last_error TEXT,
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    total_errors INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS quota_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key_id INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    tokens INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_quota_events_lookup ON quota_events(key_id, model_id, created_at);"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_usage (
                    day_pt TEXT NOT NULL,
                    key_id INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    requests INTEGER NOT NULL DEFAULT 0,
                    tokens INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day_pt, key_id, model_id)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS cooldowns (
                    key_id INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    until_ts REAL NOT NULL,
                    PRIMARY KEY (key_id, model_id)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    endpoint TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    routed_model TEXT,
                    tier TEXT,
                    transport TEXT,
                    classifier TEXT,
                    key_label TEXT,
                    status_code INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 1,
                    error TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS runtime_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # --- API Keys ---

    def sync_env_keys(self, keys: List[str]) -> int:
        added = 0
        now = time.time()
        with self._lock:
            for idx, raw_key in enumerate(keys, start=1):
                clean = raw_key.strip()
                if not clean:
                    continue
                fp = key_fingerprint(clean)
                row = self._conn.execute(
                    "SELECT id FROM api_keys WHERE fingerprint = ?", (fp,)
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        """
                        INSERT INTO api_keys (fingerprint, label, api_key, enabled, created_at)
                        VALUES (?, ?, ?, 1, ?)
                        """,
                        (fp, f"env-key-{idx}", clean, now),
                    )
                    added += 1
            self._conn.commit()
        return added

    def add_key(self, api_key: str, label: Optional[str] = None) -> KeyRecord:
        clean = api_key.strip()
        fp = key_fingerprint(clean)
        now = time.time()
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM api_keys WHERE fingerprint = ?", (fp,)
            ).fetchone()
            if existing:
                raise ValueError("API key already exists in pool")
            lbl = (label or f"key-{fp[:6]}").strip()
            cur = self._conn.execute(
                """
                INSERT INTO api_keys (fingerprint, label, api_key, enabled, created_at)
                VALUES (?, ?, ?, 1, ?)
                """,
                (fp, lbl, clean, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_key(row)

    def list_keys(self, enabled_only: bool = False) -> List[KeyRecord]:
        with self._lock:
            if enabled_only:
                rows = self._conn.execute(
                    "SELECT * FROM api_keys WHERE enabled = 1 ORDER BY id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM api_keys ORDER BY id ASC").fetchall()
            return [self._row_to_key(r) for r in rows]

    def get_key(self, key_id: int) -> Optional[KeyRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            return self._row_to_key(row) if row else None

    def update_key(
        self, key_id: int, label: Optional[str] = None, enabled: Optional[bool] = None
    ) -> Optional[KeyRecord]:
        with self._lock:
            existing = self.get_key(key_id)
            if not existing:
                return None
            new_label = label.strip() if label is not None else existing.label
            new_enabled = 1 if (enabled if enabled is not None else existing.enabled) else 0
            self._conn.execute(
                "UPDATE api_keys SET label = ?, enabled = ? WHERE id = ?",
                (new_label, new_enabled, key_id),
            )
            self._conn.commit()
            return self.get_key(key_id)

    def delete_key(self, key_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            self._conn.execute("DELETE FROM cooldowns WHERE key_id = ?", (key_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def bump_key_stats(
        self, key_id: int, is_error: bool = False, last_error: Optional[str] = None
    ) -> None:
        with self._lock:
            if is_error:
                self._conn.execute(
                    """
                    UPDATE api_keys
                    SET total_requests = total_requests + 1,
                        total_errors = total_errors + 1,
                        last_error = ?
                    WHERE id = ?
                    """,
                    ((last_error or "")[:300], key_id),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE api_keys
                    SET total_requests = total_requests + 1,
                        last_error = NULL
                    WHERE id = ?
                    """,
                    (key_id,),
                )
            self._conn.commit()

    @staticmethod
    def _row_to_key(row: sqlite3.Row) -> KeyRecord:
        return KeyRecord(
            id=int(row["id"]),
            label=str(row["label"]),
            api_key=str(row["api_key"]),
            enabled=bool(row["enabled"]),
            created_at=float(row["created_at"]),
            last_error=row["last_error"],
            total_requests=int(row["total_requests"]),
            total_errors=int(row["total_errors"]),
        )

    # --- Quota Windows & Daily Usage ---

    def record_usage(
        self,
        key_id: int,
        model_id: str,
        tokens: int,
        now_ts: Optional[float] = None,
    ) -> None:
        ts = now_ts if now_ts is not None else time.time()
        day = current_pacific_day(ts)
        safe_tokens = max(0, int(tokens))
        with self._lock:
            self._conn.execute(
                "INSERT INTO quota_events (key_id, model_id, tokens, created_at) VALUES (?, ?, ?, ?)",
                (key_id, model_id, safe_tokens, ts),
            )
            self._conn.execute(
                """
                INSERT INTO daily_usage (day_pt, key_id, model_id, requests, tokens)
                VALUES (?, ?, ?, 1, ?)
                ON CONFLICT(day_pt, key_id, model_id)
                DO UPDATE SET requests = requests + 1, tokens = tokens + excluded.tokens
                """,
                (day, key_id, model_id, safe_tokens),
            )
            # Prune events older than 120s periodically
            self._conn.execute("DELETE FROM quota_events WHERE created_at < ?", (ts - 120.0,))
            self._conn.commit()

    def get_slot_usage(
        self, key_id: int, model_id: str, now_ts: Optional[float] = None
    ) -> Tuple[int, int, int, int]:
        """Returns (rpm_60s, tpm_60s, rpd_today, tpd_today)."""
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - 60.0
        day = current_pacific_day(ts)
        with self._lock:
            win = self._conn.execute(
                """
                SELECT COUNT(*) AS cnt, COALESCE(SUM(tokens), 0) AS tok
                FROM quota_events
                WHERE key_id = ? AND model_id = ? AND created_at >= ?
                """,
                (key_id, model_id, cutoff),
            ).fetchone()
            daily = self._conn.execute(
                """
                SELECT requests, tokens FROM daily_usage
                WHERE day_pt = ? AND key_id = ? AND model_id = ?
                """,
                (day, key_id, model_id),
            ).fetchone()
        rpm = int(win["cnt"]) if win else 0
        tpm = int(win["tok"]) if win else 0
        rpd = int(daily["requests"]) if daily else 0
        tpd = int(daily["tokens"]) if daily else 0
        return rpm, tpm, rpd, tpd

    # --- Cooldowns ---

    def set_cooldown(self, key_id: int, model_id: str, reason: str, until_ts: float) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cooldowns (key_id, model_id, reason, until_ts)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key_id, model_id)
                DO UPDATE SET reason = excluded.reason, until_ts = MAX(cooldowns.until_ts, excluded.until_ts)
                """,
                (key_id, model_id, reason[:200], until_ts),
            )
            self._conn.commit()

    def get_cooldown(
        self, key_id: int, model_id: str, now_ts: Optional[float] = None
    ) -> Optional[Tuple[str, float]]:
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT reason, until_ts FROM cooldowns WHERE key_id = ? AND model_id = ?",
                (key_id, model_id),
            ).fetchone()
            if not row:
                return None
            if float(row["until_ts"]) <= ts:
                self._conn.execute(
                    "DELETE FROM cooldowns WHERE key_id = ? AND model_id = ?",
                    (key_id, model_id),
                )
                self._conn.commit()
                return None
            return str(row["reason"]), float(row["until_ts"])

    def list_active_cooldowns(self, now_ts: Optional[float] = None) -> List[Dict[str, Any]]:
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            self._conn.execute("DELETE FROM cooldowns WHERE until_ts <= ?", (ts,))
            rows = self._conn.execute(
                "SELECT key_id, model_id, reason, until_ts FROM cooldowns ORDER BY until_ts DESC"
            ).fetchall()
            self._conn.commit()
        return [
            {
                "key_id": int(r["key_id"]),
                "model_id": str(r["model_id"]),
                "reason": str(r["reason"]),
                "until_ts": float(r["until_ts"]),
                "remaining_seconds": max(0, int(float(r["until_ts"]) - ts)),
            }
            for r in rows
        ]

    def clear_cooldowns(self, key_id: Optional[int] = None) -> None:
        with self._lock:
            if key_id is not None:
                self._conn.execute("DELETE FROM cooldowns WHERE key_id = ?", (key_id,))
            else:
                self._conn.execute("DELETE FROM cooldowns")
            self._conn.commit()

    # --- Request Logs ---

    def log_request(
        self,
        *,
        endpoint: str,
        requested_model: str,
        routed_model: Optional[str],
        tier: Optional[str],
        transport: Optional[str],
        classifier: Optional[str],
        key_label: Optional[str],
        status_code: int,
        latency_ms: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        attempts: int = 1,
        error: Optional[str] = None,
    ) -> None:
        ts = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO request_logs (
                    ts, endpoint, requested_model, routed_model, tier, transport,
                    classifier, key_label, status_code, latency_ms,
                    prompt_tokens, completion_tokens, attempts, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    endpoint,
                    requested_model,
                    routed_model,
                    tier,
                    transport,
                    classifier,
                    key_label,
                    int(status_code),
                    int(latency_ms),
                    int(prompt_tokens),
                    int(completion_tokens),
                    int(attempts),
                    (error or None)[:500] if error else None,
                ),
            )
            # Keep last 2000 rows
            self._conn.execute(
                """
                DELETE FROM request_logs
                WHERE id NOT IN (SELECT id FROM request_logs ORDER BY id DESC LIMIT 2000)
                """
            )
            self._conn.commit()

    def list_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Runtime Settings ---

    def get_setting(self, key: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM runtime_settings WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None

    def set_setting(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runtime_settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, value),
            )
            self._conn.commit()

    def get_all_settings(self) -> Dict[str, str]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM runtime_settings").fetchall()
            return {str(r["key"]): str(r["value"]) for r in rows}
