"""Health check, Prometheus metrics, auth login/logout, Admin UI, and protected /admin/api/* endpoints."""

from __future__ import annotations

import asyncio
import csv
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse

from .. import __version__
from ..auth import (
    SESSION_COOKIE_NAME,
    AdminPrincipal,
    LoginRateLimiter,
    generate_session_token,
    get_admin_session_principal,
    get_client_ip,
    hash_password,
    hash_token,
    is_admin_auth_configured,
    is_https_request,
    mint_client_api_key,
    require_admin_auth,
    require_metrics_auth,
    verify_admin_credentials,
)
from ..config import GEMINI_V1BETA_BASE_URL
from ..router import GeminiRouter
from ..schemas import (
    AddKeyRequest,
    BulkAddKeysRequest,
    ChangePasswordRequest,
    ClientKeyCreateRequest,
    ClientKeyUpdateRequest,
    LoginRequest,
    UpdateConfigRequest,
    UpdateKeyRequest,
)

router = APIRouter(tags=["Admin & Health"])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _get_router(request: Request) -> GeminiRouter:
    return request.app.state.router


def _prom_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


@router.get("/health")
async def health(request: Request) -> Dict[str, Any]:
    gw = _get_router(request)
    started_at = getattr(request.app.state, "started_at", time.time())
    keys = gw.db.list_keys(enabled_only=True)
    return {
        "status": "ok",
        "service": "l2skd-router",
        "version": __version__,
        "uptime_seconds": int(time.time() - started_at),
        "active_gemini_keys": len(keys),
        "lb_strategy": gw.get_lb_strategy(),
        "model_round_robin_enabled": gw.is_model_round_robin_enabled(),
        "cache_affinity_enabled": gw.is_cache_affinity_enabled(),
        "live_session_pool_enabled": gw.is_live_session_pool_enabled(),
        "response_cache_enabled": gw.is_response_cache_enabled(),
        "fallback_unknown_model_to_auto": gw.is_fallback_unknown_model_enabled(),
        "prefer_live_for_plain_text": gw.is_prefer_live_for_plain_text_enabled(),
        "decision_classifier_enabled": gw.is_decision_classifier_enabled(),
        "live_fallback_enabled": gw.is_live_fallback_enabled(),
    }


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    request: Request,
    _: AdminPrincipal = Depends(require_metrics_auth),
) -> PlainTextResponse:
    gw = _get_router(request)
    started_at = getattr(request.app.state, "started_at", time.time())
    keys = gw.db.list_keys(enabled_only=False)
    cooldowns = gw.db.list_active_cooldowns()
    metrics_24h = gw.db.get_metrics_24h()
    lines: List[str] = [
        "# HELP l2skd_up Whether the router is running.",
        "# TYPE l2skd_up gauge",
        "l2skd_up 1",
        "# HELP l2skd_uptime_seconds Process uptime in seconds.",
        "# TYPE l2skd_uptime_seconds gauge",
        f"l2skd_uptime_seconds {int(time.time() - started_at)}",
        "# HELP l2skd_gemini_keys_total Total Gemini API keys by enabled state.",
        "# TYPE l2skd_gemini_keys_total gauge",
        f'l2skd_gemini_keys_total{{enabled="true"}} {sum(1 for k in keys if k.enabled)}',
        f'l2skd_gemini_keys_total{{enabled="false"}} {sum(1 for k in keys if not k.enabled)}',
        "# HELP l2skd_active_cooldowns Active cooldown slots.",
        "# TYPE l2skd_active_cooldowns gauge",
        f"l2skd_active_cooldowns {len(cooldowns)}",
        "# HELP l2skd_requests_24h Total requests in the trailing 24h window.",
        "# TYPE l2skd_requests_24h gauge",
        f"l2skd_requests_24h {metrics_24h['total_requests']}",
        "# HELP l2skd_errors_24h Total failed requests in the trailing 24h window.",
        "# TYPE l2skd_errors_24h gauge",
        f"l2skd_errors_24h {metrics_24h['error_requests']}",
        "# HELP l2skd_tokens_24h Total tokens recorded in the trailing 24h window.",
        "# TYPE l2skd_tokens_24h gauge",
        f'l2skd_tokens_24h{{type="prompt"}} {metrics_24h["prompt_tokens"]}',
        f'l2skd_tokens_24h{{type="completion"}} {metrics_24h["completion_tokens"]}',
        f'l2skd_tokens_24h{{type="cached"}} {metrics_24h["cached_tokens"]}',
        "# HELP l2skd_cache_hit_rate_24h Percentage of prompt tokens served from cache over 24h.",
        "# TYPE l2skd_cache_hit_rate_24h gauge",
        f'l2skd_cache_hit_rate_24h {metrics_24h["cache_hit_rate"]}',
        "# HELP l2skd_cache_affinity_entries Active prefix-sticky cache affinity bindings.",
        "# TYPE l2skd_cache_affinity_entries gauge",
        f"l2skd_cache_affinity_entries {gw.scheduler.affinity_count()}",
    ]
    live_stats = gw.live_adapter.pool_stats() if hasattr(gw.live_adapter, "pool_stats") else {}
    rc_stats = gw.response_cache.stats()
    lines.extend(
        [
            "# HELP l2skd_live_ws_sessions_warm Currently open warm Live API WebSocket sessions.",
            "# TYPE l2skd_live_ws_sessions_warm gauge",
            f"l2skd_live_ws_sessions_warm {live_stats.get('warm_ws_sessions', 0)}",
            "# HELP l2skd_live_ws_resumption_handles Stored Live API session resumption handles.",
            "# TYPE l2skd_live_ws_resumption_handles gauge",
            f"l2skd_live_ws_resumption_handles {live_stats.get('resumption_handles', 0)}",
            "# HELP l2skd_live_ws_hits_total Live API WebSocket session mode counts.",
            "# TYPE l2skd_live_ws_hits_total counter",
            f'l2skd_live_ws_hits_total{{mode="warm"}} {live_stats.get("ws_warm_hits", 0)}',
            f'l2skd_live_ws_hits_total{{mode="resumed"}} {live_stats.get("ws_resumed_hits", 0)}',
            f'l2skd_live_ws_hits_total{{mode="fresh"}} {live_stats.get("ws_fresh_connects", 0)}',
            "# HELP l2skd_response_cache_hits_total Deterministic response cache hits.",
            "# TYPE l2skd_response_cache_hits_total counter",
            f"l2skd_response_cache_hits_total {rc_stats.get('hits', 0)}",
            "# HELP l2skd_response_cache_misses_total Deterministic response cache misses.",
            "# TYPE l2skd_response_cache_misses_total counter",
            f"l2skd_response_cache_misses_total {rc_stats.get('misses', 0)}",
        ]
    )
    lines.extend(
        [
        "# HELP l2skd_latency_ms_24h Request latency percentiles over 24h.",
        "# TYPE l2skd_latency_ms_24h gauge",
        f'l2skd_latency_ms_24h{{quantile="0.5"}} {metrics_24h["latency_p50_ms"]}',
        f'l2skd_latency_ms_24h{{quantile="0.95"}} {metrics_24h["latency_p95_ms"]}',
        "# HELP l2skd_key_requests_total Cumulative requests per Gemini key.",
        "# TYPE l2skd_key_requests_total counter",
    ])
    for k in keys:
        lbl = _prom_escape(k.label)
        lines.append(f'l2skd_key_requests_total{{key="{lbl}"}} {k.total_requests}')
    lines.append("# HELP l2skd_key_errors_total Cumulative errors per Gemini key.")
    lines.append("# TYPE l2skd_key_errors_total counter")
    for k in keys:
        lbl = _prom_escape(k.label)
        lines.append(f'l2skd_key_errors_total{{key="{lbl}"}} {k.total_errors}')
    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# --- HTML Pages ---


@router.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    gw = _get_router(request)
    if not is_admin_auth_configured(gw.settings, gw.db) or get_admin_session_principal(request):
        return RedirectResponse(url="/admin", status_code=302)
    html_file = STATIC_DIR / "login.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@router.get("/admin", response_class=HTMLResponse)
async def admin_dashboard(request: Request):
    gw = _get_router(request)
    if is_admin_auth_configured(gw.settings, gw.db) and get_admin_session_principal(request) is None:
        return RedirectResponse(url="/login", status_code=302)
    html_file = STATIC_DIR / "admin.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


# --- Session Auth API ---


@router.post("/admin/api/auth/login")
async def auth_login(body: LoginRequest, request: Request, response: Response):
    gw = _get_router(request)
    ip = get_client_ip(request)
    limiter: LoginRateLimiter = request.app.state.login_rate_limiter

    retry_after = limiter.check(ip)
    if retry_after is not None:
        gw.db.log_audit(
            actor=body.username,
            action="login_rate_limited",
            ip=ip,
            detail=f"Blocked for {retry_after}s",
        )
        return JSONResponse(
            status_code=429,
            content={"error": f"Too many failed login attempts. Try again in {retry_after}s."},
            headers={"Retry-After": str(retry_after)},
        )

    if not is_admin_auth_configured(gw.settings, gw.db):
        return {"ok": True, "username": "admin", "auth_required": False}

    if not verify_admin_credentials(gw.settings, gw.db, body.username, body.password):
        limiter.record_failure(ip)
        gw.db.log_audit(
            actor=body.username,
            action="login_failed",
            ip=ip,
        )
        return JSONResponse(
            status_code=401,
            content={"error": "Invalid username or password."},
        )

    limiter.clear(ip)
    ttl_hours = gw.settings.session_ttl_hours * (7 if body.remember else 1)
    ttl_seconds = max(3600, int(ttl_hours * 3600))
    raw_token = generate_session_token()
    token_h = hash_token(raw_token)
    username = body.username.strip()
    ua = request.headers.get("user-agent")
    sess = gw.db.create_session(
        token_hash=token_h,
        username=username,
        ttl_seconds=ttl_seconds,
        ip=ip,
        user_agent=ua,
    )
    gw.db.log_audit(actor=username, action="login_success", ip=ip)

    res = JSONResponse(
        content={
            "ok": True,
            "username": username,
            "expires_at": sess["expires_at"],
        }
    )
    res.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )
    return res


@router.post("/admin/api/auth/logout")
async def auth_logout(request: Request):
    gw = _get_router(request)
    cookie = request.cookies.get(SESSION_COOKIE_NAME)
    ip = get_client_ip(request)
    if cookie:
        token_h = hash_token(cookie)
        sess = gw.db.get_session(token_h, touch=False)
        gw.db.delete_session(token_h)
        if sess:
            gw.db.log_audit(actor=str(sess["username"]), action="logout", ip=ip)
    res = JSONResponse(content={"ok": True})
    res.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return res


@router.get("/admin/api/auth/me")
async def auth_me(
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {
        "username": principal.username,
        "auth_method": principal.auth_method,
        "using_custom_password": bool(gw.db.get_setting("admin_password_hash")),
    }


@router.post("/admin/api/auth/password")
async def auth_change_password(
    body: ChangePasswordRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    ip = get_client_ip(request)
    if not verify_admin_credentials(gw.settings, gw.db, principal.username, body.current_password):
        raise HTTPException(status_code=400, detail={"error": "Current password is incorrect."})
    new_hash = hash_password(body.new_password)
    gw.db.set_setting("admin_password_hash", new_hash)
    gw.db.set_setting("admin_username", principal.username)
    gw.db.delete_all_sessions()

    # Re-issue a fresh session cookie for the caller so they stay logged in
    ttl_seconds = max(3600, int(gw.settings.session_ttl_hours * 3600))
    raw_token = generate_session_token()
    gw.db.create_session(
        token_hash=hash_token(raw_token),
        username=principal.username,
        ttl_seconds=ttl_seconds,
        ip=ip,
        user_agent=request.headers.get("user-agent"),
    )
    gw.db.log_audit(actor=principal.username, action="password_changed", ip=ip)
    res = JSONResponse(content={"ok": True})
    res.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        max_age=ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=is_https_request(request),
        path="/",
    )
    return res


@router.get("/admin/api/sessions")
async def admin_list_sessions(
    request: Request,
    _: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"sessions": gw.db.list_sessions()}


@router.delete("/admin/api/sessions")
async def admin_revoke_all_sessions(
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    count = gw.db.delete_all_sessions()
    gw.db.log_audit(
        actor=principal.username,
        action="sessions_revoked_all",
        ip=get_client_ip(request),
        detail=f"Revoked {count} sessions",
    )
    res = JSONResponse(content={"revoked": count})
    res.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return res


# --- Status, Metrics & Config ---


@router.get("/admin/api/status")
async def admin_status(
    request: Request, _: AdminPrincipal = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    snap = gw.scheduler.status_snapshot()
    snap["version"] = __version__
    snap["config"] = {
        "lb_strategy": gw.get_lb_strategy(),
        "enable_model_round_robin": gw.is_model_round_robin_enabled(),
        "enable_cache_affinity": gw.is_cache_affinity_enabled(),
        "enable_live_session_pool": gw.is_live_session_pool_enabled(),
        "enable_response_cache": gw.is_response_cache_enabled(),
        "enable_chat_response_cache": gw.is_chat_response_cache_enabled(),
        "fallback_unknown_model_to_auto": gw.is_fallback_unknown_model_enabled(),
        "prefer_live_for_plain_text": gw.is_prefer_live_for_plain_text_enabled(),
        "enable_decision_classifier": gw.is_decision_classifier_enabled(),
        "enable_live_fallback": gw.is_live_fallback_enabled(),
        "live_ws_timeout_seconds": gw.settings.live_ws_timeout_seconds,
        "decision_timeout_seconds": gw.settings.decision_timeout_seconds,
    }
    snap["cache_affinity_entries"] = gw.scheduler.affinity_count()
    snap["live_pool"] = gw.live_adapter.pool_stats() if hasattr(gw.live_adapter, "pool_stats") else {}
    snap["response_cache"] = gw.response_cache.stats()
    snap["keys"] = [k.public_dict() for k in gw.db.list_keys(enabled_only=False)]
    snap["client_keys_count"] = len(gw.db.list_client_keys())
    return snap


@router.get("/admin/api/metrics")
async def admin_metrics(
    request: Request, _: AdminPrincipal = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return gw.db.get_metrics_24h()


@router.get("/admin/api/config")
async def admin_get_config(
    request: Request, _: AdminPrincipal = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {
        "lb_strategy": gw.get_lb_strategy(),
        "enable_model_round_robin": gw.is_model_round_robin_enabled(),
        "enable_cache_affinity": gw.is_cache_affinity_enabled(),
        "enable_live_session_pool": gw.is_live_session_pool_enabled(),
        "enable_response_cache": gw.is_response_cache_enabled(),
        "enable_chat_response_cache": gw.is_chat_response_cache_enabled(),
        "fallback_unknown_model_to_auto": gw.is_fallback_unknown_model_enabled(),
        "prefer_live_for_plain_text": gw.is_prefer_live_for_plain_text_enabled(),
        "enable_decision_classifier": gw.is_decision_classifier_enabled(),
        "enable_live_fallback": gw.is_live_fallback_enabled(),
        "live_ws_timeout_seconds": gw.settings.live_ws_timeout_seconds,
        "decision_timeout_seconds": gw.settings.decision_timeout_seconds,
    }


@router.patch("/admin/api/config")
async def admin_update_config(
    body: UpdateConfigRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    changes: List[str] = []
    if body.lb_strategy is not None:
        gw.db.set_setting("lb_strategy", body.lb_strategy)
        changes.append(f"lb_strategy={body.lb_strategy}")
    if body.enable_model_round_robin is not None:
        val = "true" if body.enable_model_round_robin else "false"
        gw.db.set_setting("enable_model_round_robin", val)
        changes.append(f"model_rr={val}")
    if body.enable_cache_affinity is not None:
        val = "true" if body.enable_cache_affinity else "false"
        gw.db.set_setting("enable_cache_affinity", val)
        changes.append(f"cache_affinity={val}")
    if body.enable_live_session_pool is not None:
        val = "true" if body.enable_live_session_pool else "false"
        gw.db.set_setting("enable_live_session_pool", val)
        changes.append(f"live_session_pool={val}")
    if body.enable_response_cache is not None:
        val = "true" if body.enable_response_cache else "false"
        gw.db.set_setting("enable_response_cache", val)
        changes.append(f"response_cache={val}")
    if body.enable_chat_response_cache is not None:
        val = "true" if body.enable_chat_response_cache else "false"
        gw.db.set_setting("enable_chat_response_cache", val)
        changes.append(f"chat_response_cache={val}")
    if body.fallback_unknown_model_to_auto is not None:
        val = "true" if body.fallback_unknown_model_to_auto else "false"
        gw.db.set_setting("fallback_unknown_model_to_auto", val)
        changes.append(f"fallback_unknown={val}")
    if body.prefer_live_for_plain_text is not None:
        val = "true" if body.prefer_live_for_plain_text else "false"
        gw.db.set_setting("prefer_live_for_plain_text", val)
        changes.append(f"prefer_live={val}")
    if body.enable_decision_classifier is not None:
        val = "true" if body.enable_decision_classifier else "false"
        gw.db.set_setting("enable_decision_classifier", val)
        changes.append(f"decision_classifier={val}")
    if body.enable_live_fallback is not None:
        val = "true" if body.enable_live_fallback else "false"
        gw.db.set_setting("enable_live_fallback", val)
        changes.append(f"live_fallback={val}")
    if changes:
        gw.db.log_audit(
            actor=principal.username,
            action="config_updated",
            ip=get_client_ip(request),
            detail=", ".join(changes),
        )
    return await admin_get_config(request, principal)


# --- Gemini Upstream API Keys ---


@router.get("/admin/api/keys")
async def admin_list_keys(
    request: Request, _: AdminPrincipal = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"keys": [k.public_dict() for k in gw.db.list_keys(enabled_only=False)]}


@router.post("/admin/api/keys")
async def admin_add_key(
    body: AddKeyRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    try:
        rec = gw.db.add_key(body.api_key, label=body.label, weight=body.weight)
        gw.db.log_audit(
            actor=principal.username,
            action="key_added",
            target=rec.label,
            ip=get_client_ip(request),
            detail=f"weight={rec.weight}",
        )
        return JSONResponse(status_code=201, content=rec.public_dict())
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc


@router.post("/admin/api/keys/bulk")
async def admin_bulk_add_keys(
    body: BulkAddKeysRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    result = gw.db.bulk_add_keys(body.raw_text, default_weight=body.default_weight)
    gw.db.log_audit(
        actor=principal.username,
        action="keys_bulk_imported",
        ip=get_client_ip(request),
        detail=f"added={len(result['added'])}, skipped={len(result['skipped'])}",
    )
    return result


@router.post("/admin/api/keys/test-all")
async def admin_test_all_keys(
    request: Request,
    _: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    keys = gw.db.list_keys(enabled_only=False)

    async def _probe(rec):
        t0 = time.perf_counter()
        try:
            async with httpx.AsyncClient(timeout=12.0) as client:
                resp = await client.get(
                    f"{GEMINI_V1BETA_BASE_URL}/models",
                    params={"key": rec.api_key, "pageSize": 5},
                )
            ok = resp.status_code == 200
            return {
                "id": rec.id,
                "label": rec.label,
                "ok": ok,
                "status_code": resp.status_code,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": None if ok else resp.text[:200],
            }
        except Exception as exc:
            return {
                "id": rec.id,
                "label": rec.label,
                "ok": False,
                "status_code": 0,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
                "error": str(exc)[:200],
            }

    results = await asyncio.gather(*[_probe(k) for k in keys]) if keys else []
    return {"results": results}


@router.patch("/admin/api/keys/{key_id}")
async def admin_update_key(
    key_id: int,
    body: UpdateKeyRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rec = gw.db.update_key(key_id, label=body.label, enabled=body.enabled, weight=body.weight)
    if not rec:
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    gw.db.log_audit(
        actor=principal.username,
        action="key_updated",
        target=rec.label,
        ip=get_client_ip(request),
        detail=f"enabled={rec.enabled}, weight={rec.weight}",
    )
    return rec.public_dict()


@router.delete("/admin/api/keys/{key_id}")
async def admin_delete_key(
    key_id: int,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    existing = gw.db.get_key(key_id)
    if not gw.db.delete_key(key_id):
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    gw.db.log_audit(
        actor=principal.username,
        action="key_deleted",
        target=existing.label if existing else str(key_id),
        ip=get_client_ip(request),
    )
    return {"deleted": True, "id": key_id}


@router.post("/admin/api/keys/{key_id}/test")
async def admin_test_key(
    key_id: int,
    request: Request,
    _: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rec = gw.db.get_key(key_id)
    if not rec:
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{GEMINI_V1BETA_BASE_URL}/models",
            params={"key": rec.api_key, "pageSize": 5},
        )
    ok = resp.status_code == 200
    return {
        "ok": ok,
        "status_code": resp.status_code,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "key": rec.public_dict(),
        "models_count": len(resp.json().get("models", [])) if ok else 0,
        "error": None if ok else resp.text[:300],
    }


@router.post("/admin/api/cooldowns/clear")
async def admin_clear_cooldowns(
    request: Request,
    key_id: Optional[int] = None,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    gw.db.clear_cooldowns(key_id=key_id)
    gw.db.log_audit(
        actor=principal.username,
        action="cooldowns_cleared",
        target=f"key:{key_id}" if key_id is not None else "all",
        ip=get_client_ip(request),
    )
    return {"cleared": True}


@router.post("/admin/api/cache/clear")
async def admin_clear_caches(
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    resp_cleared = gw.response_cache.clear()
    affinity_cleared = gw.scheduler.affinity_count()
    gw.scheduler.clear_affinity()
    live_cleared = (
        await gw.live_adapter.clear_pool() if hasattr(gw.live_adapter, "clear_pool") else 0
    )
    gw.db.log_audit(
        actor=principal.username,
        action="caches_flushed",
        ip=get_client_ip(request),
        detail=f"response={resp_cleared}, affinity={affinity_cleared}, live_ws={live_cleared}",
    )
    return {
        "cleared": True,
        "response_cache_entries": resp_cleared,
        "affinity_entries": affinity_cleared,
        "live_ws_sessions": live_cleared,
    }


# --- Per-App Client API Keys ---


@router.get("/admin/api/client-keys")
async def admin_list_client_keys(
    request: Request, _: AdminPrincipal = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"client_keys": [k.public_dict() for k in gw.db.list_client_keys()]}


@router.post("/admin/api/client-keys")
async def admin_create_client_key(
    body: ClientKeyCreateRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    plaintext, prefix, key_h = mint_client_api_key()
    rec = gw.db.create_client_key(
        name=body.name,
        key_prefix=prefix,
        key_hash=key_h,
        rpm_limit=body.rpm_limit,
        allowed_models=body.allowed_models,
    )
    gw.db.log_audit(
        actor=principal.username,
        action="client_key_created",
        target=rec.name,
        ip=get_client_ip(request),
        detail=f"rpm={rec.rpm_limit}",
    )
    payload = rec.public_dict()
    payload["api_key"] = plaintext  # Shown only once on creation
    return JSONResponse(status_code=201, content=payload)


@router.patch("/admin/api/client-keys/{client_key_id}")
async def admin_update_client_key(
    client_key_id: int,
    body: ClientKeyUpdateRequest,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rec = gw.db.update_client_key(
        client_key_id,
        name=body.name,
        enabled=body.enabled,
        rpm_limit=body.rpm_limit,
        allowed_models=body.allowed_models,
    )
    if not rec:
        raise HTTPException(status_code=404, detail={"error": "Client key not found"})
    gw.db.log_audit(
        actor=principal.username,
        action="client_key_updated",
        target=rec.name,
        ip=get_client_ip(request),
        detail=f"enabled={rec.enabled}, rpm={rec.rpm_limit}",
    )
    return rec.public_dict()


@router.delete("/admin/api/client-keys/{client_key_id}")
async def admin_delete_client_key(
    client_key_id: int,
    request: Request,
    principal: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    existing = gw.db.get_client_key(client_key_id)
    if not gw.db.delete_client_key(client_key_id):
        raise HTTPException(status_code=404, detail={"error": "Client key not found"})
    gw.db.log_audit(
        actor=principal.username,
        action="client_key_deleted",
        target=existing.name if existing else str(client_key_id),
        ip=get_client_ip(request),
    )
    return {"deleted": True, "id": client_key_id}


# --- Logs & Audit ---


@router.get("/admin/api/logs")
async def admin_logs(
    request: Request,
    limit: int = 100,
    tier: Optional[str] = None,
    model: Optional[str] = None,
    key_label: Optional[str] = None,
    client_key_name: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    _: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {
        "logs": gw.db.list_logs(
            limit=limit,
            tier=tier or None,
            model=model or None,
            key_label=key_label or None,
            client_key_name=client_key_name or None,
            status=status or None,
            search=search or None,
        )
    }


@router.get("/admin/api/logs/export")
async def admin_logs_export(
    request: Request,
    limit: int = 500,
    tier: Optional[str] = None,
    model: Optional[str] = None,
    key_label: Optional[str] = None,
    status: Optional[str] = None,
    search: Optional[str] = None,
    _: AdminPrincipal = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rows = gw.db.list_logs(
        limit=limit,
        tier=tier or None,
        model=model or None,
        key_label=key_label or None,
        status=status or None,
        search=search or None,
    )
    buf = io.StringIO()
    cols = [
        "id",
        "ts",
        "endpoint",
        "requested_model",
        "routed_model",
        "tier",
        "transport",
        "classifier",
        "key_label",
        "client_key_name",
        "status_code",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "attempts",
        "error",
    ]
    writer = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="l2skd-router-logs.csv"'},
    )


@router.get("/admin/api/audit")
async def admin_audit_logs(
    request: Request,
    limit: int = 100,
    _: AdminPrincipal = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"audit": gw.db.list_audit_logs(limit=limit)}
