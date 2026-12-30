"""SQLite persistence layer for keys, quota windows, cooldowns, logs, sessions, and client keys."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")
_ENC_PREFIX = "enc:v1:"


def _derive_enc_keys(secret: str) -> Tuple[bytes, bytes]:
    raw = secret.encode("utf-8")
    enc_key = hashlib.sha256(b"l2skd:enc:v1:" + raw).digest()
    mac_key = hashlib.sha256(b"l2skd:mac:v1:" + raw).digest()
    return enc_key, mac_key


def _xor_keystream(data: bytes, enc_key: bytes, nonce: bytes) -> bytes:
    out = bytearray(len(data))
    counter = 0
    offset = 0
    while offset < len(data):
        block = hmac.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        take = min(len(block), len(data) - offset)
        for i in range(take):
            out[offset + i] = data[offset + i] ^ block[i]
        offset += take
        counter += 1
    return bytes(out)


def _encrypt_with_key(plaintext: str, secret: str) -> str:
    if not secret or plaintext.startswith(_ENC_PREFIX):
        return plaintext
    enc_key, mac_key = _derive_enc_keys(secret)
    nonce = secrets.token_bytes(16)
    ct = _xor_keystream(plaintext.encode("utf-8"), enc_key, nonce)
    tag = hmac.new(mac_key, b"v1" + nonce + ct, hashlib.sha256).digest()
    blob = base64.urlsafe_b64encode(nonce + ct + tag).decode("ascii")
    return _ENC_PREFIX + blob


def _decrypt_with_key(value: str, secret: str) -> str:
    if not value.startswith(_ENC_PREFIX):
        return value
    if not secret:
        raise ValueError("ENCRYPTION_KEY is required to decrypt stored API keys")
    enc_key, mac_key = _derive_enc_keys(secret)
    raw = base64.urlsafe_b64decode(value[len(_ENC_PREFIX) :].encode("ascii"))
    if len(raw) < 48:
        raise ValueError("Corrupted encrypted API key payload")
    nonce = raw[:16]
    tag = raw[-32:]
    ct = raw[16:-32]
    expected_tag = hmac.new(mac_key, b"v1" + nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Encrypted API key integrity check failed")
    return _xor_keystream(ct, enc_key, nonce).decode("utf-8")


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
    weight: int = 1
    avg_latency_ms: float = 0.0
    consecutive_errors: int = 0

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
            "weight": self.weight,
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "consecutive_errors": self.consecutive_errors,
        }


@dataclass
class ClientKeyRecord:
    id: int
    name: str
    key_prefix: str
    key_hash: str
    enabled: bool
    rpm_limit: int
    allowed_models: List[str] = field(default_factory=list)
    created_at: float = 0.0
    last_used_at: Optional[float] = None
    total_requests: int = 0

    def public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "key_prefix": self.key_prefix,
            "enabled": self.enabled,
            "rpm_limit": self.rpm_limit,
            "allowed_models": self.allowed_models,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "total_requests": self.total_requests,
        }


class RouterDB:
    """Thread-safe SQLite repository using WAL mode."""

    def __init__(self, db_path: str = "./data/router.db", encryption_key: str = "") -> None:
        self.db_path = db_path
        self._encryption_key = (encryption_key or "").strip()
        self._last_quota_prune_ts = 0.0
        self._quota_writes_since_prune = 0
        self._last_log_prune_ts = 0.0
        self._log_writes_since_prune = 0
        self._last_audit_prune_ts = 0.0
        self._audit_writes_since_prune = 0
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        if self._encryption_key:
            self._migrate_encrypt_keys()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _table_columns(self, table: str) -> set[str]:
        rows = self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(r["name"]) for r in rows}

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
                    total_errors INTEGER NOT NULL DEFAULT 0,
                    weight INTEGER NOT NULL DEFAULT 1,
                    avg_latency_ms REAL NOT NULL DEFAULT 0,
                    consecutive_errors INTEGER NOT NULL DEFAULT 0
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
                    client_key_name TEXT,
                    status_code INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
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
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS client_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    key_prefix TEXT NOT NULL,
                    key_hash TEXT UNIQUE NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    rpm_limit INTEGER NOT NULL DEFAULT 0,
                    allowed_models TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    last_used_at REAL,
                    total_requests INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS admin_sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    ip TEXT,
                    user_agent TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target TEXT,
                    ip TEXT,
                    detail TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS live_sessions (
                    session_key TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    resumption_handle TEXT NOT NULL,
                    sent_turns_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()
            self._migrate_existing_tables()
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_request_logs_ts ON request_logs(ts DESC);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_logs_ts ON audit_logs(ts DESC);"
            )
            self._conn.commit()

    def _migrate_existing_tables(self) -> None:
        api_cols = self._table_columns("api_keys")
        if "weight" not in api_cols:
            self._conn.execute("ALTER TABLE api_keys ADD COLUMN weight INTEGER NOT NULL DEFAULT 1;")
        if "avg_latency_ms" not in api_cols:
            self._conn.execute(
                "ALTER TABLE api_keys ADD COLUMN avg_latency_ms REAL NOT NULL DEFAULT 0;"
            )
        if "consecutive_errors" not in api_cols:
            self._conn.execute(
                "ALTER TABLE api_keys ADD COLUMN consecutive_errors INTEGER NOT NULL DEFAULT 0;"
            )

        log_cols = self._table_columns("request_logs")
        if "client_key_name" not in log_cols:
            self._conn.execute("ALTER TABLE request_logs ADD COLUMN client_key_name TEXT;")
        if "cached_tokens" not in log_cols:
            self._conn.execute(
                "ALTER TABLE request_logs ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0;"
            )
        self._conn.commit()

    def _migrate_encrypt_keys(self) -> None:
        if not self._encryption_key:
            return
        with self._lock:
            rows = self._conn.execute("SELECT id, api_key FROM api_keys").fetchall()
            updated = 0
            for r in rows:
                val = str(r["api_key"])
                if not val.startswith(_ENC_PREFIX):
                    enc_val = _encrypt_with_key(val, self._encryption_key)
                    self._conn.execute(
                        "UPDATE api_keys SET api_key = ? WHERE id = ?", (enc_val, int(r["id"]))
                    )
                    updated += 1
            if updated:
                self._conn.commit()

    def _encode_api_key(self, raw_key: str) -> str:
        if self._encryption_key:
            return _encrypt_with_key(raw_key, self._encryption_key)
        return raw_key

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
                        (fp, f"env-key-{idx}", self._encode_api_key(clean), now),
                    )
                    added += 1
            self._conn.commit()
        return added

    def add_key(self, api_key: str, label: Optional[str] = None, weight: int = 1) -> KeyRecord:
        clean = api_key.strip()
        fp = key_fingerprint(clean)
        now = time.time()
        safe_weight = max(1, min(100, int(weight)))
        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM api_keys WHERE fingerprint = ?", (fp,)
            ).fetchone()
            if existing:
                raise ValueError("API key already exists in pool")
            lbl = (label or f"key-{fp[:6]}").strip()
            cur = self._conn.execute(
                """
                INSERT INTO api_keys (fingerprint, label, api_key, enabled, created_at, weight)
                VALUES (?, ?, ?, 1, ?, ?)
                """,
                (fp, lbl, self._encode_api_key(clean), now, safe_weight),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM api_keys WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_key(row)

    def bulk_add_keys(self, raw_text: str, default_weight: int = 1) -> Dict[str, Any]:
        """Parses lines of `label=key`, `label:key`, or bare `key`."""
        added: List[Dict[str, Any]] = []
        skipped: List[Dict[str, str]] = []
        for raw_line in (raw_text or "").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            label: Optional[str] = None
            key_val = line
            for sep in ("=", ":", ","):
                if sep in line:
                    left, right = line.split(sep, 1)
                    if len(right.strip()) >= 10:
                        label = left.strip() or None
                        key_val = right.strip()
                        break
            if len(key_val) < 10:
                skipped.append({"line": line[:24], "reason": "too_short"})
                continue
            try:
                rec = self.add_key(key_val, label=label, weight=default_weight)
                added.append(rec.public_dict())
            except ValueError:
                skipped.append({"line": mask_key(key_val), "reason": "duplicate"})
        return {"added": added, "skipped": skipped}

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
        self,
        key_id: int,
        label: Optional[str] = None,
        enabled: Optional[bool] = None,
        weight: Optional[int] = None,
    ) -> Optional[KeyRecord]:
        with self._lock:
            existing = self.get_key(key_id)
            if not existing:
                return None
            new_label = label.strip() if label is not None else existing.label
            new_enabled = 1 if (enabled if enabled is not None else existing.enabled) else 0
            new_weight = (
                max(1, min(100, int(weight))) if weight is not None else existing.weight
            )
            self._conn.execute(
                "UPDATE api_keys SET label = ?, enabled = ?, weight = ? WHERE id = ?",
                (new_label, new_enabled, new_weight, key_id),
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
                        consecutive_errors = consecutive_errors + 1,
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
                        consecutive_errors = 0,
                        last_error = NULL
                    WHERE id = ?
                    """,
                    (key_id,),
                )
            self._conn.commit()

    def record_key_latency(self, key_id: int, latency_ms: float, alpha: float = 0.25) -> None:
        sample = max(0.0, float(latency_ms))
        with self._lock:
            row = self._conn.execute(
                "SELECT avg_latency_ms FROM api_keys WHERE id = ?", (key_id,)
            ).fetchone()
            if not row:
                return
            prev = float(row["avg_latency_ms"] or 0.0)
            updated = sample if prev <= 0.0 else (prev * (1.0 - alpha) + sample * alpha)
            self._conn.execute(
                "UPDATE api_keys SET avg_latency_ms = ?, consecutive_errors = 0 WHERE id = ?",
                (updated, key_id),
            )
            self._conn.commit()

    def _row_to_key(self, row: sqlite3.Row) -> KeyRecord:
        keys = set(row.keys())
        stored_key = str(row["api_key"])
        plain_key = _decrypt_with_key(stored_key, self._encryption_key)
        return KeyRecord(
            id=int(row["id"]),
            label=str(row["label"]),
            api_key=plain_key,
            enabled=bool(row["enabled"]),
            created_at=float(row["created_at"]),
            last_error=row["last_error"],
            total_requests=int(row["total_requests"]),
            total_errors=int(row["total_errors"]),
            weight=int(row["weight"]) if "weight" in keys and row["weight"] is not None else 1,
            avg_latency_ms=(
                float(row["avg_latency_ms"])
                if "avg_latency_ms" in keys and row["avg_latency_ms"] is not None
                else 0.0
            ),
            consecutive_errors=(
                int(row["consecutive_errors"])
                if "consecutive_errors" in keys and row["consecutive_errors"] is not None
                else 0
            ),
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
            # Prune events older than 120s periodically to reduce write contention
            self._quota_writes_since_prune += 1
            if (
                self._quota_writes_since_prune >= 100
                or (ts - self._last_quota_prune_ts) >= 60.0
            ):
                self._conn.execute("DELETE FROM quota_events WHERE created_at < ?", (ts - 120.0,))
                self._quota_writes_since_prune = 0
                self._last_quota_prune_ts = ts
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

    # --- Request Logs & Metrics ---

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
        cached_tokens: int = 0,
        attempts: int = 1,
        error: Optional[str] = None,
        client_key_name: Optional[str] = None,
        ts: Optional[float] = None,
    ) -> int:
        event_ts = ts if ts is not None else time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO request_logs (
                    ts, endpoint, requested_model, routed_model, tier, transport,
                    classifier, key_label, client_key_name, status_code, latency_ms,
                    prompt_tokens, completion_tokens, cached_tokens, attempts, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_ts,
                    endpoint,
                    requested_model,
                    routed_model,
                    tier,
                    transport,
                    classifier,
                    key_label,
                    client_key_name,
                    int(status_code),
                    int(latency_ms),
                    int(prompt_tokens),
                    int(completion_tokens),
                    max(0, int(cached_tokens)),
                    int(attempts),
                    (error or None)[:500] if error else None,
                ),
            )
            log_id = int(cur.lastrowid or 0)
            # Keep last 5000 rows, pruned periodically rather than on every request
            self._log_writes_since_prune += 1
            if (
                self._log_writes_since_prune >= 100
                or (event_ts - self._last_log_prune_ts) >= 60.0
            ):
                self._conn.execute(
                    """
                    DELETE FROM request_logs
                    WHERE id NOT IN (SELECT id FROM request_logs ORDER BY id DESC LIMIT 5000)
                    """
                )
                self._log_writes_since_prune = 0
                self._last_log_prune_ts = event_ts
            self._conn.commit()
            return log_id

    def update_request_log_tokens(
        self,
        log_id: int,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        cached_tokens: Optional[int] = None,
        latency_ms: Optional[int] = None,
    ) -> None:
        if not log_id:
            return
        sets: List[str] = []
        params: List[Any] = []
        if prompt_tokens is not None and prompt_tokens >= 0:
            sets.append("prompt_tokens = ?")
            params.append(int(prompt_tokens))
        if completion_tokens is not None and completion_tokens >= 0:
            sets.append("completion_tokens = ?")
            params.append(int(completion_tokens))
        if cached_tokens is not None and cached_tokens >= 0:
            sets.append("cached_tokens = ?")
            params.append(int(cached_tokens))
        if latency_ms is not None and latency_ms >= 0:
            sets.append("latency_ms = ?")
            params.append(int(latency_ms))
        if not sets:
            return
        params.append(int(log_id))
        with self._lock:
            self._conn.execute(
                f"UPDATE request_logs SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            self._conn.commit()

    def list_logs(
        self,
        limit: int = 100,
        *,
        tier: Optional[str] = None,
        model: Optional[str] = None,
        key_label: Optional[str] = None,
        client_key_name: Optional[str] = None,
        status: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(1000, int(limit)))
        clauses: List[str] = []
        params: List[Any] = []
        if tier:
            clauses.append("tier = ?")
            params.append(tier)
        if model:
            clauses.append("(routed_model = ? OR requested_model = ?)")
            params.extend([model, model])
        if key_label:
            clauses.append("key_label = ?")
            params.append(key_label)
        if client_key_name:
            clauses.append("client_key_name = ?")
            params.append(client_key_name)
        if status == "ok":
            clauses.append("status_code < 400")
        elif status == "error":
            clauses.append("status_code >= 400")
        elif status and status.isdigit():
            clauses.append("status_code = ?")
            params.append(int(status))
        if search:
            like = f"%{search}%"
            clauses.append(
                "(requested_model LIKE ? OR routed_model LIKE ? OR key_label LIKE ? OR error LIKE ? OR client_key_name LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(safe_limit)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM request_logs {where_sql} ORDER BY id DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_metrics_24h(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - 86400.0
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, routed_model, tier, transport, key_label, status_code,
                       latency_ms, prompt_tokens, completion_tokens, cached_tokens
                FROM request_logs
                WHERE ts >= ?
                ORDER BY ts ASC
                """,
                (cutoff,),
            ).fetchall()

        total = len(rows)
        ok_count = 0
        err_count = 0
        prompt_sum = 0
        comp_sum = 0
        cached_sum = 0
        latencies: List[int] = []
        by_model: Dict[str, int] = {}
        by_key: Dict[str, int] = {}
        by_tier: Dict[str, int] = {}
        by_transport: Dict[str, int] = {}

        # 24 hourly buckets ending at current hour
        current_hour_start = int(ts // 3600) * 3600
        buckets: List[Dict[str, Any]] = []
        bucket_map: Dict[int, Dict[str, Any]] = {}
        for i in range(23, -1, -1):
            b_ts = current_hour_start - i * 3600
            b = {"hour_ts": b_ts, "requests": 0, "errors": 0, "tokens": 0, "cached_tokens": 0}
            buckets.append(b)
            bucket_map[b_ts] = b

        for r in rows:
            sc = int(r["status_code"])
            if sc < 400:
                ok_count += 1
            else:
                err_count += 1
            pt = int(r["prompt_tokens"] or 0)
            ct = int(r["completion_tokens"] or 0)
            cht = int(r["cached_tokens"] or 0)
            prompt_sum += pt
            comp_sum += ct
            cached_sum += cht
            lat = int(r["latency_ms"] or 0)
            if lat > 0:
                latencies.append(lat)
            rm = str(r["routed_model"] or "none")
            by_model[rm] = by_model.get(rm, 0) + 1
            kl = str(r["key_label"] or "none")
            by_key[kl] = by_key.get(kl, 0) + 1
            tr = str(r["tier"] or "none")
            by_tier[tr] = by_tier.get(tr, 0) + 1
            tp = str(r["transport"] or "none")
            by_transport[tp] = by_transport.get(tp, 0) + 1

            bh = int(float(r["ts"]) // 3600) * 3600
            if bh in bucket_map:
                bucket_map[bh]["requests"] += 1
                if sc >= 400:
                    bucket_map[bh]["errors"] += 1
                bucket_map[bh]["tokens"] += pt + ct
                bucket_map[bh]["cached_tokens"] += cht

        latencies.sort()

        def _pct(p: float) -> int:
            if not latencies:
                return 0
            idx = min(len(latencies) - 1, int(round((len(latencies) - 1) * p)))
            return latencies[idx]

        return {
            "window_hours": 24,
            "total_requests": total,
            "ok_requests": ok_count,
            "error_requests": err_count,
            "error_rate": round((err_count / total) * 100.0, 2) if total else 0.0,
            "prompt_tokens": prompt_sum,
            "completion_tokens": comp_sum,
            "cached_tokens": cached_sum,
            "cache_hit_rate": round((cached_sum / prompt_sum) * 100.0, 2) if prompt_sum else 0.0,
            "total_tokens": prompt_sum + comp_sum,
            "latency_p50_ms": _pct(0.50),
            "latency_p95_ms": _pct(0.95),
            "latency_avg_ms": int(sum(latencies) / len(latencies)) if latencies else 0,
            "by_model": by_model,
            "by_key": by_key,
            "by_tier": by_tier,
            "by_transport": by_transport,
            "hourly": buckets,
        }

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

    # --- Client API Keys ---

    def create_client_key(
        self,
        *,
        name: str,
        key_prefix: str,
        key_hash: str,
        rpm_limit: int = 0,
        allowed_models: Optional[List[str]] = None,
    ) -> ClientKeyRecord:
        now = time.time()
        models_json = json.dumps([m.strip() for m in (allowed_models or []) if m.strip()])
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO client_keys (
                    name, key_prefix, key_hash, enabled, rpm_limit, allowed_models, created_at
                ) VALUES (?, ?, ?, 1, ?, ?, ?)
                """,
                (name.strip(), key_prefix, key_hash, max(0, int(rpm_limit)), models_json, now),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM client_keys WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_client_key(row)

    def get_client_key_by_hash(self, key_hash: str) -> Optional[ClientKeyRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM client_keys WHERE key_hash = ?", (key_hash,)
            ).fetchone()
            return self._row_to_client_key(row) if row else None

    def get_client_key(self, client_key_id: int) -> Optional[ClientKeyRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM client_keys WHERE id = ?", (client_key_id,)
            ).fetchone()
            return self._row_to_client_key(row) if row else None

    def list_client_keys(self) -> List[ClientKeyRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM client_keys ORDER BY id ASC").fetchall()
            return [self._row_to_client_key(r) for r in rows]

    def update_client_key(
        self,
        client_key_id: int,
        *,
        name: Optional[str] = None,
        enabled: Optional[bool] = None,
        rpm_limit: Optional[int] = None,
        allowed_models: Optional[List[str]] = None,
    ) -> Optional[ClientKeyRecord]:
        with self._lock:
            existing = self.get_client_key(client_key_id)
            if not existing:
                return None
            new_name = name.strip() if name is not None else existing.name
            new_enabled = 1 if (enabled if enabled is not None else existing.enabled) else 0
            new_rpm = max(0, int(rpm_limit)) if rpm_limit is not None else existing.rpm_limit
            new_models = (
                [m.strip() for m in allowed_models if m.strip()]
                if allowed_models is not None
                else existing.allowed_models
            )
            self._conn.execute(
                """
                UPDATE client_keys
                SET name = ?, enabled = ?, rpm_limit = ?, allowed_models = ?
                WHERE id = ?
                """,
                (new_name, new_enabled, new_rpm, json.dumps(new_models), client_key_id),
            )
            self._conn.commit()
            return self.get_client_key(client_key_id)

    def delete_client_key(self, client_key_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM client_keys WHERE id = ?", (client_key_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def touch_client_key_usage(self, client_key_id: int) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                UPDATE client_keys
                SET last_used_at = ?, total_requests = total_requests + 1
                WHERE id = ?
                """,
                (now, client_key_id),
            )
            self._conn.commit()

    @staticmethod
    def _row_to_client_key(row: sqlite3.Row) -> ClientKeyRecord:
        try:
            models = json.loads(row["allowed_models"] or "[]")
            if not isinstance(models, list):
                models = []
        except Exception:
            models = []
        return ClientKeyRecord(
            id=int(row["id"]),
            name=str(row["name"]),
            key_prefix=str(row["key_prefix"]),
            key_hash=str(row["key_hash"]),
            enabled=bool(row["enabled"]),
            rpm_limit=int(row["rpm_limit"] or 0),
            allowed_models=[str(m) for m in models],
            created_at=float(row["created_at"]),
            last_used_at=float(row["last_used_at"]) if row["last_used_at"] is not None else None,
            total_requests=int(row["total_requests"] or 0),
        )

    # --- Admin Sessions ---

    def create_session(
        self,
        *,
        token_hash: str,
        username: str,
        ttl_seconds: int,
        ip: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        expires = now + max(60, int(ttl_seconds))
        with self._lock:
            self._conn.execute("DELETE FROM admin_sessions WHERE expires_at <= ?", (now,))
            self._conn.execute(
                """
                INSERT INTO admin_sessions (
                    token_hash, username, created_at, expires_at, last_seen_at, ip, user_agent
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token_hash,
                    username,
                    now,
                    expires,
                    now,
                    (ip or "")[:64] or None,
                    (user_agent or "")[:200] or None,
                ),
            )
            self._conn.commit()
        return {
            "username": username,
            "created_at": now,
            "expires_at": expires,
            "ip": ip,
            "user_agent": user_agent,
        }

    def get_session(self, token_hash: str, touch: bool = True) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM admin_sessions WHERE token_hash = ?", (token_hash,)
            ).fetchone()
            if not row:
                return None
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM admin_sessions WHERE token_hash = ?", (token_hash,))
                self._conn.commit()
                return None
            if touch and (now - float(row["last_seen_at"])) > 30.0:
                self._conn.execute(
                    "UPDATE admin_sessions SET last_seen_at = ? WHERE token_hash = ?",
                    (now, token_hash),
                )
                self._conn.commit()
            return dict(row)

    def delete_session(self, token_hash: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM admin_sessions WHERE token_hash = ?", (token_hash,)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def delete_all_sessions(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM admin_sessions")
            self._conn.commit()
            return cur.rowcount

    def list_sessions(self) -> List[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._conn.execute("DELETE FROM admin_sessions WHERE expires_at <= ?", (now,))
            rows = self._conn.execute(
                """
                SELECT token_hash, username, created_at, expires_at, last_seen_at, ip, user_agent
                FROM admin_sessions
                ORDER BY last_seen_at DESC
                """
            ).fetchall()
            self._conn.commit()
        return [
            {
                "id": str(r["token_hash"])[:12],
                "username": str(r["username"]),
                "created_at": float(r["created_at"]),
                "expires_at": float(r["expires_at"]),
                "last_seen_at": float(r["last_seen_at"]),
                "ip": r["ip"],
                "user_agent": r["user_agent"],
            }
            for r in rows
        ]

    # --- Audit Logs ---

    def log_audit(
        self,
        *,
        actor: str,
        action: str,
        target: Optional[str] = None,
        ip: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_logs (ts, actor, action, target, ip, detail)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    actor[:64],
                    action[:64],
                    (target or None)[:120] if target else None,
                    (ip or None)[:64] if ip else None,
                    (detail or None)[:400] if detail else None,
                ),
            )
            self._audit_writes_since_prune += 1
            if (
                self._audit_writes_since_prune >= 50
                or (now - self._last_audit_prune_ts) >= 300.0
            ):
                self._conn.execute(
                    """
                    DELETE FROM audit_logs
                    WHERE id NOT IN (SELECT id FROM audit_logs ORDER BY id DESC LIMIT 1000)
                    """
                )
                self._audit_writes_since_prune = 0
                self._last_audit_prune_ts = now
            self._conn.commit()

    def list_audit_logs(self, limit: int = 100) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (safe_limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Persistent Live API Sessions ---

    def save_live_session(
        self,
        session_key: str,
        model_id: str,
        resumption_handle: str,
        sent_turns: List[Tuple[str, str]],
        updated_at: Optional[float] = None,
    ) -> None:
        ts = updated_at if updated_at is not None else time.time()
        turns_json = json.dumps([[r, t] for r, t in sent_turns], ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO live_sessions (
                    session_key, model_id, resumption_handle, sent_turns_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    model_id = excluded.model_id,
                    resumption_handle = excluded.resumption_handle,
                    sent_turns_json = excluded.sent_turns_json,
                    updated_at = excluded.updated_at
                """,
                (session_key, model_id, resumption_handle, turns_json, ts),
            )
            self._conn.commit()

    def get_live_session(
        self,
        session_key: str,
        max_age_seconds: float = 5400.0,
        now_ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM live_sessions WHERE session_key = ?", (session_key,)
            ).fetchone()
            if not row:
                return None
            if (ts - float(row["updated_at"])) >= max_age_seconds:
                self._conn.execute(
                    "DELETE FROM live_sessions WHERE session_key = ?", (session_key,)
                )
                self._conn.commit()
                return None
            try:
                raw_turns = json.loads(row["sent_turns_json"] or "[]")
                sent_turns = [
                    (str(item[0]), str(item[1]))
                    for item in raw_turns
                    if isinstance(item, (list, tuple)) and len(item) == 2
                ]
            except Exception:
                sent_turns = []
            return {
                "session_key": str(row["session_key"]),
                "model_id": str(row["model_id"]),
                "resumption_handle": str(row["resumption_handle"]),
                "sent_turns": sent_turns,
                "updated_at": float(row["updated_at"]),
            }

    def delete_live_session(self, session_key: str) -> None:
        with self._lock:
            self._conn.execute(
                "DELETE FROM live_sessions WHERE session_key = ?", (session_key,)
            )
            self._conn.commit()

    def clear_live_sessions(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM live_sessions")
            self._conn.commit()
            return cur.rowcount

    def count_live_sessions(
        self, max_age_seconds: float = 5400.0, now_ts: Optional[float] = None
    ) -> int:
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - max_age_seconds
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM live_sessions WHERE updated_at > ?", (cutoff,)
            ).fetchone()
            return int(row["cnt"]) if row else 0
