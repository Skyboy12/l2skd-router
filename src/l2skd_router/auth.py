"""Authentication, password hashing (scrypt), session cookies, rate limiting, and client keys."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request

from .config import Settings
from .db import RouterDB
from .schemas import openai_error_body

SESSION_COOKIE_NAME = "l2skd_session"
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1


def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt_hex),
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n, r, p = int(parts[1]), int(parts[2]), int(parts[3])
        salt = bytes.fromhex(parts[4])
        expected = bytes.fromhex(parts[5])
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p)
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)


def mint_client_api_key() -> Tuple[str, str, str]:
    """Returns (plaintext_key, prefix, sha256_hash)."""
    raw = f"sk-l2skd-{secrets.token_urlsafe(24)}"
    return raw, raw[:14] + "...", hash_token(raw)


def get_client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip")
    if cf_ip:
        return cf_ip.strip()
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def is_https_request(request: Request) -> bool:
    if request.url.scheme == "https":
        return True
    proto = request.headers.get("x-forwarded-proto", "")
    return proto.split(",")[0].strip().lower() == "https"


class LoginRateLimiter:
    """Sliding-window per-IP rate limiter for admin login attempts."""

    def __init__(self, max_attempts: int = 10, window_seconds: int = 900) -> None:
        self.max_attempts = max(1, int(max_attempts))
        self.window_seconds = max(10, int(window_seconds))
        self._lock = threading.Lock()
        self._attempts: Dict[str, Deque[float]] = {}

    def check(self, key: str, now_ts: Optional[float] = None) -> Optional[int]:
        """Returns Retry-After seconds if blocked, else None."""
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._attempts.get(key)
            if not q:
                return None
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_attempts:
                retry = max(1, int(q[0] + self.window_seconds - ts))
                return retry
            return None

    def record_failure(self, key: str, now_ts: Optional[float] = None) -> None:
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - self.window_seconds
        with self._lock:
            q = self._attempts.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            q.append(ts)

    def clear(self, key: str) -> None:
        with self._lock:
            self._attempts.pop(key, None)


class ClientRpmLimiter:
    """Sliding-window per-client-key RPM limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[int, Deque[float]] = {}

    def check_and_record(
        self, client_key_id: int, rpm_limit: int, now_ts: Optional[float] = None
    ) -> Optional[int]:
        if rpm_limit <= 0:
            return None
        ts = now_ts if now_ts is not None else time.time()
        cutoff = ts - 60.0
        with self._lock:
            q = self._hits.setdefault(client_key_id, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= rpm_limit:
                return max(1, int(q[0] + 60.0 - ts))
            q.append(ts)
            return None


@dataclass(frozen=True)
class AdminPrincipal:
    username: str
    auth_method: str  # "session" | "token" | "dev"
    session_hash: Optional[str] = None


@dataclass(frozen=True)
class ClientAuthContext:
    name: str
    source: str  # "env" | "db" | "anonymous"
    client_key_id: Optional[int] = None
    allowed_models: List[str] = field(default_factory=list)


def is_admin_auth_configured(settings: Settings, db: RouterDB) -> bool:
    return bool(settings.admin_token.strip() or db.get_setting("admin_password_hash"))


def verify_admin_credentials(
    settings: Settings, db: RouterDB, username: str, password: str
) -> bool:
    expected_user = (db.get_setting("admin_username") or settings.admin_username or "admin").strip()
    user_ok = secrets.compare_digest(username.strip(), expected_user)
    stored_hash = db.get_setting("admin_password_hash")
    if stored_hash:
        return user_ok and verify_password(password, stored_hash)
    expected_token = settings.admin_token.strip()
    if not expected_token:
        return False
    return user_ok and secrets.compare_digest(password, expected_token)


def get_admin_session_principal(request: Request) -> Optional[AdminPrincipal]:
    cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if not cookie:
        return None
    db: RouterDB = request.app.state.db
    token_h = hash_token(cookie)
    sess = db.get_session(token_h, touch=True)
    if not sess:
        return None
    return AdminPrincipal(
        username=str(sess["username"]),
        auth_method="session",
        session_hash=token_h,
    )


def _verify_csrf_for_cookie_session(request: Request) -> None:
    if request.method.upper() not in ("POST", "PUT", "PATCH", "DELETE"):
        return
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=403,
            detail={"error": "Cross-site state-changing request blocked (CSRF protection)."},
        )
    origin = (request.headers.get("origin") or "").strip()
    if not origin:
        return
    if origin.lower() == "null":
        raise HTTPException(
            status_code=403,
            detail={"error": "Invalid Origin header blocked (CSRF protection)."},
        )
    origin_host = urlparse(origin).netloc.lower()
    if not origin_host:
        raise HTTPException(
            status_code=403,
            detail={"error": "Invalid Origin header blocked (CSRF protection)."},
        )
    allowed_hosts: set[str] = set()
    xfh = request.headers.get("x-forwarded-host", "")
    if xfh:
        allowed_hosts.add(xfh.split(",")[0].strip().lower())
    host = request.headers.get("host", "")
    if host:
        allowed_hosts.add(host.strip().lower())
    settings: Settings = request.app.state.settings
    for entry in settings.cors_origins:
        if entry == "*":
            continue
        parsed = urlparse(entry).netloc.lower()
        allowed_hosts.add(parsed or entry.strip().lower())
    if origin_host not in allowed_hosts:
        raise HTTPException(
            status_code=403,
            detail={"error": "Origin mismatch blocked (CSRF protection)."},
        )


def _extract_admin_credential(
    x_admin_token: Optional[str],
    authorization: Optional[str],
) -> str:
    provided = (x_admin_token or "").strip()
    if provided:
        return provided
    if not authorization:
        return ""
    auth_lower = authorization.lower()
    if auth_lower.startswith("bearer "):
        return authorization[7:].strip()
    if auth_lower.startswith("basic "):
        b64_part = authorization[6:].strip()
        try:
            decoded = base64.b64decode(b64_part).decode("utf-8")
        except Exception:
            return ""
        if ":" in decoded:
            return decoded.split(":", 1)[1]
        return decoded
    return ""


def require_admin_auth(
    request: Request,
    x_admin_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> AdminPrincipal:
    settings: Settings = request.app.state.settings
    db: RouterDB = request.app.state.db

    # 1. Valid session cookie (with CSRF check on state-changing methods)
    principal = get_admin_session_principal(request)
    if principal is not None:
        _verify_csrf_for_cookie_session(request)
        return principal

    # 2. Dev mode (no admin token and no password hash set)
    if not is_admin_auth_configured(settings, db):
        return AdminPrincipal(username="admin", auth_method="dev")

    # 3. API token header (X-Admin-Token or Authorization: Bearer <ADMIN_TOKEN>)
    expected = settings.admin_token.strip()
    provided = (x_admin_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if expected and provided and secrets.compare_digest(provided, expected):
        return AdminPrincipal(
            username=db.get_setting("admin_username") or settings.admin_username or "admin",
            auth_method="token",
        )

    raise HTTPException(
        status_code=401,
        detail={"error": "Authentication required. Sign in at /login or pass X-Admin-Token."},
    )


def require_metrics_auth(
    request: Request,
    x_admin_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> AdminPrincipal:
    """Protects GET /metrics; accepts session cookie, .env ADMIN_TOKEN, or stored admin password."""
    settings: Settings = request.app.state.settings
    db: RouterDB = request.app.state.db

    # 1. Valid session cookie
    principal = get_admin_session_principal(request)
    if principal is not None:
        return principal

    # 2. Dev mode (no admin token and no password hash set)
    if not is_admin_auth_configured(settings, db):
        return AdminPrincipal(username="admin", auth_method="dev")

    # 3. X-Admin-Token, Authorization: Bearer <secret>, or Authorization: Basic <user:secret>
    provided = _extract_admin_credential(x_admin_token, authorization)
    if provided:
        expected_token = settings.admin_token.strip()
        stored_hash = db.get_setting("admin_password_hash")
        token_ok = bool(expected_token) and secrets.compare_digest(provided, expected_token)
        password_ok = bool(stored_hash) and verify_password(provided, stored_hash)
        if token_ok or password_ok:
            return AdminPrincipal(
                username=db.get_setting("admin_username") or settings.admin_username or "admin",
                auth_method="token",
            )

    raise HTTPException(
        status_code=401,
        detail={
            "error": (
                "Authentication required for /metrics. "
                "Pass X-Admin-Token or Authorization: Bearer <ADMIN_TOKEN|password>."
            )
        },
        headers={"WWW-Authenticate": 'Bearer realm="l2skd-metrics"'},
    )


def require_client_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> ClientAuthContext:
    settings: Settings = request.app.state.settings
    db: RouterDB = request.app.state.db
    env_keys = settings.router_api_keys
    db_keys = db.list_client_keys()

    # Local dev mode: only open if neither env keys nor DB client keys exist
    if not env_keys and not db_keys:
        return ClientAuthContext(name="anonymous", source="anonymous")

    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail=openai_error_body(
                "Missing or invalid Authorization header. Expected 'Bearer <ROUTER_API_KEY>'.",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )
    token = authorization[7:].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail=openai_error_body(
                "Empty API key provided.",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )

    # 1. Check .env ROUTER_API_KEYS
    for idx, env_k in enumerate(env_keys, start=1):
        if secrets.compare_digest(token, env_k):
            return ClientAuthContext(name=f"env-router-{idx}", source="env")

    # 2. Check SQLite client_keys
    key_h = hash_token(token)
    rec = db.get_client_key_by_hash(key_h)
    if rec is not None:
        if not rec.enabled:
            raise HTTPException(
                status_code=403,
                detail=openai_error_body(
                    f"Client API key '{rec.name}' is disabled.",
                    error_type="authentication_error",
                    code="api_key_disabled",
                ),
            )
        limiter: ClientRpmLimiter = request.app.state.client_rpm_limiter
        retry = limiter.check_and_record(rec.id, rec.rpm_limit)
        if retry is not None:
            raise HTTPException(
                status_code=429,
                detail=openai_error_body(
                    f"Client key '{rec.name}' exceeded its {rec.rpm_limit} RPM limit.",
                    error_type="rate_limit_error",
                    code="client_rate_limit_exceeded",
                ),
                headers={"Retry-After": str(retry)},
            )
        db.touch_client_key_usage(rec.id)
        return ClientAuthContext(
            name=rec.name,
            source="db",
            client_key_id=rec.id,
            allowed_models=rec.allowed_models,
        )

    raise HTTPException(
        status_code=401,
        detail=openai_error_body(
            "Incorrect API key provided.",
            error_type="authentication_error",
            code="invalid_api_key",
        ),
    )
