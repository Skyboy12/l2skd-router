"""Health check, Admin HTML dashboard, and protected /admin/api/* endpoints."""

from __future__ import annotations

import secrets
import time
from pathlib import Path
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from .. import __version__
from ..config import GEMINI_V1BETA_BASE_URL
from ..router import GeminiRouter
from ..schemas import AddKeyRequest, UpdateConfigRequest, UpdateKeyRequest

router = APIRouter(tags=["Admin & Health"])
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _get_router(request: Request) -> GeminiRouter:
    return request.app.state.router


def require_admin_auth(
    request: Request,
    x_admin_token: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    expected = request.app.state.settings.admin_token
    if not expected:
        return
    provided = (x_admin_token or "").strip()
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail={"error": "Unauthorized admin token"})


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
        "decision_classifier_enabled": gw.is_decision_classifier_enabled(),
        "live_fallback_enabled": gw.is_live_fallback_enabled(),
    }


@router.get("/admin", response_class=HTMLResponse)
async def admin_dashboard() -> HTMLResponse:
    html_file = STATIC_DIR / "admin.html"
    return HTMLResponse(content=html_file.read_text(encoding="utf-8"))


@router.get("/admin/api/status")
async def admin_status(
    request: Request, _: None = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    snap = gw.scheduler.status_snapshot()
    snap["version"] = __version__
    snap["config"] = {
        "enable_decision_classifier": gw.is_decision_classifier_enabled(),
        "enable_live_fallback": gw.is_live_fallback_enabled(),
        "live_ws_timeout_seconds": gw.settings.live_ws_timeout_seconds,
    }
    snap["keys"] = [k.public_dict() for k in gw.db.list_keys(enabled_only=False)]
    return snap


@router.get("/admin/api/keys")
async def admin_list_keys(
    request: Request, _: None = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"keys": [k.public_dict() for k in gw.db.list_keys(enabled_only=False)]}


@router.post("/admin/api/keys")
async def admin_add_key(
    body: AddKeyRequest,
    request: Request,
    _: None = Depends(require_admin_auth),
):
    gw = _get_router(request)
    try:
        rec = gw.db.add_key(body.api_key, label=body.label)
        return JSONResponse(status_code=201, content=rec.public_dict())
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"error": str(exc)}) from exc


@router.patch("/admin/api/keys/{key_id}")
async def admin_update_key(
    key_id: int,
    body: UpdateKeyRequest,
    request: Request,
    _: None = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rec = gw.db.update_key(key_id, label=body.label, enabled=body.enabled)
    if not rec:
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    return rec.public_dict()


@router.delete("/admin/api/keys/{key_id}")
async def admin_delete_key(
    key_id: int,
    request: Request,
    _: None = Depends(require_admin_auth),
):
    gw = _get_router(request)
    if not gw.db.delete_key(key_id):
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    return {"deleted": True, "id": key_id}


@router.post("/admin/api/keys/{key_id}/test")
async def admin_test_key(
    key_id: int,
    request: Request,
    _: None = Depends(require_admin_auth),
):
    gw = _get_router(request)
    rec = gw.db.get_key(key_id)
    if not rec:
        raise HTTPException(status_code=404, detail={"error": "Key not found"})
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(
            f"{GEMINI_V1BETA_BASE_URL}/models",
            params={"key": rec.api_key, "pageSize": 5},
        )
    ok = resp.status_code == 200
    return {
        "ok": ok,
        "status_code": resp.status_code,
        "key": rec.public_dict(),
        "models_count": len(resp.json().get("models", [])) if ok else 0,
        "error": None if ok else resp.text[:300],
    }


@router.post("/admin/api/cooldowns/clear")
async def admin_clear_cooldowns(
    request: Request,
    key_id: Optional[int] = None,
    _: None = Depends(require_admin_auth),
):
    gw = _get_router(request)
    gw.db.clear_cooldowns(key_id=key_id)
    return {"cleared": True}


@router.get("/admin/api/logs")
async def admin_logs(
    request: Request,
    limit: int = 100,
    _: None = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {"logs": gw.db.list_logs(limit=limit)}


@router.get("/admin/api/config")
async def admin_get_config(
    request: Request, _: None = Depends(require_admin_auth)
) -> Dict[str, Any]:
    gw = _get_router(request)
    return {
        "enable_decision_classifier": gw.is_decision_classifier_enabled(),
        "enable_live_fallback": gw.is_live_fallback_enabled(),
        "live_ws_timeout_seconds": gw.settings.live_ws_timeout_seconds,
        "decision_timeout_seconds": gw.settings.decision_timeout_seconds,
    }


@router.patch("/admin/api/config")
async def admin_update_config(
    body: UpdateConfigRequest,
    request: Request,
    _: None = Depends(require_admin_auth),
) -> Dict[str, Any]:
    gw = _get_router(request)
    if body.enable_decision_classifier is not None:
        gw.db.set_setting(
            "enable_decision_classifier", "true" if body.enable_decision_classifier else "false"
        )
    if body.enable_live_fallback is not None:
        gw.db.set_setting(
            "enable_live_fallback", "true" if body.enable_live_fallback else "false"
        )
    return await admin_get_config(request)
