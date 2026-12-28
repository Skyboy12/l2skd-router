"""FastAPI application entry point for L2SKD OpenAI-compatible Gemini Router."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from . import __version__
from .config import Settings
from .db import RouterDB
from .router import GeminiRouter
from .routes import admin, openai_v1
from .schemas import openai_error_body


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
        app_db = db or RouterDB(cfg.db_path)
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
        description="Smart OpenAI-compatible gateway over Google AI Studio Free-tier REST Pool, Decisions API, and Live API WebSocket Bridge.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "X-Router-Requested-Model",
            "X-Router-Selected-Model",
            "X-Router-Tier",
            "X-Router-Transport",
            "X-Router-Classifier",
            "X-Router-Attempts",
        ],
    )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        if request.url.path.startswith("/v1/"):
            if isinstance(exc.detail, dict) and "error" in exc.detail:
                return JSONResponse(status_code=exc.status_code, content=exc.detail)
            return JSONResponse(
                status_code=exc.status_code,
                content=openai_error_body(
                    str(exc.detail),
                    error_type="authentication_error" if exc.status_code == 401 else "invalid_request_error",
                ),
            )
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.get("/", include_in_schema=False)
    async def root():
        return RedirectResponse(url="/admin")

    app.include_router(admin.router)
    app.include_router(openai_v1.router)
    return app


app = create_app()
