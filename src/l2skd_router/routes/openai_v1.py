"""OpenAI-compatible /v1 API endpoints."""

from __future__ import annotations

import asyncio
import secrets
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from google import genai

from ..adapters.base import UpstreamError
from ..config import MODEL_CATALOG, VIRTUAL_MODELS
from ..router import GeminiRouter
from ..schemas import (
    ChatCompletionRequest,
    DecisionRequest,
    EmbeddingRequest,
    openai_error_body,
)

router = APIRouter(prefix="/v1", tags=["OpenAI-Compatible API"])


def _get_router(request: Request) -> GeminiRouter:
    return request.app.state.router


def require_client_auth(
    request: Request,
    authorization: Optional[str] = Header(default=None),
) -> str:
    allowed = request.app.state.settings.router_api_keys
    if not allowed:
        # Local dev mode without configured keys
        return "anonymous"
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
    if not any(secrets.compare_digest(token, k) for k in allowed):
        raise HTTPException(
            status_code=401,
            detail=openai_error_body(
                "Incorrect API key provided.",
                error_type="authentication_error",
                code="invalid_api_key",
            ),
        )
    return token


def _list_model_entries() -> List[Dict[str, Any]]:
    now = int(time.time())
    data: List[Dict[str, Any]] = []
    for vid, meta in VIRTUAL_MODELS.items():
        data.append(
            {
                "id": vid,
                "object": "model",
                "created": now,
                "owned_by": meta["owned_by"],
                "description": meta["description"],
            }
        )
    for spec in MODEL_CATALOG.values():
        data.append(
            {
                "id": spec.id,
                "object": "model",
                "created": now,
                "owned_by": spec.owned_by,
                "tier": spec.tier,
                "transport": spec.transport,
                "limits": {
                    "rpm": spec.rpm,
                    "tpm": spec.tpm,
                    "rpd": spec.rpd,
                },
            }
        )
    return data


@router.get("/models")
async def list_models(_: str = Depends(require_client_auth)) -> Dict[str, Any]:
    return {"object": "list", "data": _list_model_entries()}


@router.get("/models/{model_id}")
async def get_model(model_id: str, _: str = Depends(require_client_auth)) -> JSONResponse:
    for entry in _list_model_entries():
        if entry["id"] == model_id:
            return JSONResponse(entry)
    return JSONResponse(
        status_code=404,
        content=openai_error_body(
            f"The model '{model_id}' does not exist.",
            error_type="invalid_request_error",
            param="model",
            code="model_not_found",
        ),
    )


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    _: str = Depends(require_client_auth),
):
    gw = _get_router(request)
    try:
        res = await gw.route_chat_completion(body.model_dump(exclude_none=True))
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(
                exc.message,
                error_type=exc.error_type,
                code=f"http_{exc.status_code}",
            ),
        )

    if res.stream is not None:
        headers = {
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **res.headers,
        }
        return StreamingResponse(
            res.stream,
            media_type="text/event-stream",
            headers=headers,
        )

    return JSONResponse(
        content=res.completion.payload if res.completion else {},
        headers=res.headers,
    )


@router.post("/embeddings")
async def embeddings(
    body: EmbeddingRequest,
    request: Request,
    _: str = Depends(require_client_auth),
):
    gw = _get_router(request)
    try:
        res = await gw.route_embeddings(body.model_dump(exclude_none=True))
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type),
        )
    return JSONResponse(
        content=res.completion.payload if res.completion else {},
        headers=res.headers,
    )


@router.post("/audio/transcriptions")
async def audio_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    _: str = Depends(require_client_auth),
):
    gw = _get_router(request)
    audio_bytes = await file.read()
    if not audio_bytes:
        return JSONResponse(
            status_code=400,
            content=openai_error_body("Uploaded audio file is empty.", param="file"),
        )
    try:
        text, headers = await gw.route_transcription(
            audio_bytes=audio_bytes,
            filename=file.filename or "audio.wav",
            content_type=file.content_type or "audio/wav",
            requested_model=model,
            language=language,
            prompt=prompt,
        )
    except UpstreamError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=openai_error_body(exc.message, error_type=exc.error_type),
        )

    if response_format == "text":
        return PlainTextResponse(content=text, headers=headers)
    if response_format == "verbose_json":
        return JSONResponse(
            content={"task": "transcribe", "language": language or "auto", "text": text},
            headers=headers,
        )
    return JSONResponse(content={"text": text}, headers=headers)


@router.post("/decisions")
async def decisions_proxy(
    body: DecisionRequest,
    request: Request,
    _: str = Depends(require_client_auth),
):
    """Direct proxy for Gemini Decisions API (200 RPM / 10K RPD per model)."""
    gw = _get_router(request)
    keys = gw.db.list_keys(enabled_only=True)
    if not keys:
        return JSONResponse(
            status_code=503,
            content=openai_error_body("No enabled Gemini API keys configured.", error_type="server_error"),
        )
    model_id = body.model.replace("models/", "")
    last_err: Optional[str] = None
    for key in keys:
        if gw.db.get_cooldown(key.id, model_id) is not None:
            continue
        client = genai.Client(api_key=key.api_key, http_options={"api_version": "v1beta"})
        try:
            resp = await asyncio.wait_for(
                asyncio.to_thread(
                    client.decisions.create,
                    model=f"models/{model_id}",
                    input=body.input,
                    questions=body.questions,
                    api_version="v1beta",
                ),
                timeout=20.0,
            )
            gw.db.record_usage(key.id, model_id, max(20, len(str(body.input)) // 4))
            gw.db.bump_key_stats(key.id, is_error=False)
            payload = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            return JSONResponse(content=payload)
        except Exception as exc:
            last_err = str(exc)
            gw.db.bump_key_stats(key.id, is_error=True, last_error=last_err)
            gw.scheduler.mark_error(key.id, model_id, 502, last_err)
            continue
    return JSONResponse(
        status_code=502,
        content=openai_error_body(last_err or "Decisions API request failed", error_type="upstream_error"),
    )
