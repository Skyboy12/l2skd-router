"""FastAPI application entry point for L2SKD OpenAI-compatible Gemini Router."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from . import __version__
from .auth import ClientRpmLimiter, LoginRateLimiter
from .config import Settings
from .db import RouterDB
from .router import GeminiRouter
from .routes import admin, openai_v1
from .schemas import openai_error_body

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type:
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
            )
        return response


def create_app(
    settings: Optional[Settings] = None,
    db: Optional[RouterDB] = None,
    router: Optional[GeminiRouter] = None,
) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.started_at = time.time()
        app.state.settings = cfg
        app.state.login_rate_limiter = LoginRateLimiter(
            max_attempts=cfg.login_rate_limit_max,
            window_seconds=cfg.login_rate_limit_window_s,
        )
        app.state.client_rpm_limiter = ClientRpmLimiter()
        app_db = db or RouterDB(cfg.db_path, encryption_key=cfg.encryption_key)
        app_db.sync_env_keys(cfg.gemini_api_keys)
        app.state.db = app_db
        app_router = router or GeminiRouter(cfg, app_db)
        app.state.router = app_router
        try:
            yield
        finally:
            if router is None:
                await app_router.aclose()
            if db is None:
                app_db.close()

    app = FastAPI(
        title="L2SKD OpenAI-Compatible Gemini Router",
        version=__version__,
        description=(
            "Smart OpenAI-compatible gateway over Google AI Studio Free-tier REST Pool, "
            "Decisions API, and Live API WebSocket Bridge with round-robin balancing."
        ),
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
        lifespan=lifespan,
    )

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=("*" not in cfg.cors_origins),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Router-Requested-Model",
            "X-Router-Selected-Model",
            "X-Router-Tier",
            "X-Router-Transport",
            "X-Router-Classifier",
            "X-Router-Attempts",
            "X-Router-Strategy",
            "X-Router-Key",
            "X-Router-Cache-Affinity",
            "X-Router-Live-Session",
            "X-Router-Response-Cache",
        ],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        headers = exc.headers or None
        if request.url.path.startswith("/v1/"):
            if isinstance(exc.detail, dict) and "error" in exc.detail:
                return JSONResponse(status_code=exc.status_code, content=exc.detail, headers=headers)
            return JSONResponse(
                status_code=exc.status_code,
                content=openai_error_body(
                    str(exc.detail),
                    error_type=(
                        "authentication_error"
                        if exc.status_code == 401
                        else "rate_limit_error"
                        if exc.status_code == 429
                        else "invalid_request_error"
                    ),
                ),
                headers=headers,
            )
        content = exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail}
        return JSONResponse(status_code=exc.status_code, content=content, headers=headers)

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/admin", status_code=302)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(admin.router)
    app.include_router(openai_v1.router)
    return app


app = create_app()
