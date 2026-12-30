"""Tests for v0.3.1 hardening, /metrics auth, CSRF, docs toggle, upload cap, streaming fixes, encryption, and live persistence."""

from __future__ import annotations

import base64
import json
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from l2skd_router.adapters.live_ws_adapter import LiveWsAdapter
from l2skd_router.adapters.rest_adapter import RestAdapter
from l2skd_router.auth import hash_password
from l2skd_router.config import MODEL_CATALOG, Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app
from l2skd_router.router import GeminiRouter, RouteResponse


def test_metrics_auth_modes():
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-test",
        ADMIN_USERNAME="admin",
        ADMIN_TOKEN="env-admin-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
    )
    db = RouterDB(":memory:")
    db.set_setting("admin_password_hash", hash_password("custom-scrypt-pass"))
    app = create_app(settings=cfg, db=db)

    with TestClient(app) as client:
        # Unauthenticated -> 401
        r0 = client.get("/metrics")
        assert r0.status_code == 401
        assert "www-authenticate" in r0.headers

        # .env ADMIN_TOKEN via X-Admin-Token and Bearer
        assert client.get("/metrics", headers={"X-Admin-Token": "env-admin-secret"}).status_code == 200
        assert (
            client.get("/metrics", headers={"Authorization": "Bearer env-admin-secret"}).status_code
            == 200
        )

        # Stored scrypt password via X-Admin-Token, Bearer, and Basic
        assert client.get("/metrics", headers={"X-Admin-Token": "custom-scrypt-pass"}).status_code == 200
        assert (
            client.get("/metrics", headers={"Authorization": "Bearer custom-scrypt-pass"}).status_code
            == 200
        )
        basic_pw = base64.b64encode(b"admin:custom-scrypt-pass").decode("ascii")
        assert (
            client.get("/metrics", headers={"Authorization": f"Basic {basic_pw}"}).status_code == 200
        )
        basic_tok = base64.b64encode(b"prom:env-admin-secret").decode("ascii")
        assert (
            client.get("/metrics", headers={"Authorization": f"Basic {basic_tok}"}).status_code == 200
        )

        # Wrong secret -> 401
        assert client.get("/metrics", headers={"X-Admin-Token": "wrong"}).status_code == 401

        # Session cookie -> 200
        login = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "custom-scrypt-pass"},
        )
        assert login.status_code == 200
        assert client.get("/metrics").status_code == 200

    # Dev mode (neither ADMIN_TOKEN nor password hash set) -> open
    dev_cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="",
        ADMIN_TOKEN="",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
    )
    dev_db = RouterDB(":memory:")
    with TestClient(create_app(settings=dev_cfg, db=dev_db)) as client:
        assert client.get("/metrics").status_code == 200


def test_enable_docs_toggle_and_cors_credentials():
    cfg_off = Settings(DB_PATH=":memory:", ENABLE_DOCS=False, CORS_ORIGINS="*")
    with TestClient(create_app(settings=cfg_off, db=RouterDB(":memory:"))) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        resp = client.get("/health", headers={"Origin": "https://other.example"})
        assert resp.headers.get("access-control-allow-credentials") != "true"

    cfg_on = Settings(
        DB_PATH=":memory:",
        ENABLE_DOCS=True,
        CORS_ORIGINS="https://console.example",
    )
    with TestClient(create_app(settings=cfg_on, db=RouterDB(":memory:"))) as client:
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        resp = client.get("/health", headers={"Origin": "https://console.example"})
        assert resp.headers.get("access-control-allow-credentials") == "true"


def test_csrf_protection_for_cookie_authenticated_admin_requests():
    cfg = Settings(
        DB_PATH=":memory:",
        ADMIN_USERNAME="admin",
        ADMIN_TOKEN="adm-csrf-secret",
        CORS_ORIGINS="https://app.allowed.example",
    )
    with TestClient(create_app(settings=cfg, db=RouterDB(":memory:"))) as client:
        login = client.post(
            "/admin/api/auth/login",
            json={"username": "admin", "password": "adm-csrf-secret"},
        )
        assert login.status_code == 200

        # Cross-site Sec-Fetch-Site blocked
        r_cross = client.patch(
            "/admin/api/config",
            headers={"Sec-Fetch-Site": "cross-site"},
            json={"lb_strategy": "least_loaded"},
        )
        assert r_cross.status_code == 403

        # Mismatched Origin blocked
        r_bad_origin = client.patch(
            "/admin/api/config",
            headers={"Origin": "https://evil.example"},
            json={"lb_strategy": "least_loaded"},
        )
        assert r_bad_origin.status_code == 403

        # Same-origin (testserver) allowed
        r_same = client.patch(
            "/admin/api/config",
            headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
            json={"lb_strategy": "least_loaded"},
        )
        assert r_same.status_code == 200

        # Token-auth without cookie bypasses browser CSRF check
        client.post("/admin/api/auth/logout")
        r_tok = client.patch(
            "/admin/api/config",
            headers={"X-Admin-Token": "adm-csrf-secret", "Origin": "https://evil.example"},
            json={"lb_strategy": "round_robin"},
        )
        assert r_tok.status_code == 200


def test_audio_upload_size_limit_returns_413():
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-test",
        MAX_AUDIO_UPLOAD_MB=1,
    )
    with TestClient(create_app(settings=cfg, db=RouterDB(":memory:"))) as client:
        big_payload = b"0" * (1024 * 1024 + 16)
        r = client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer sk-test"},
            files={"file": ("big.wav", big_payload, "audio/wav")},
            data={"model": "whisper-1"},
        )
        assert r.status_code == 413
        assert r.json()["error"]["code"] == "file_too_large"


@pytest.mark.asyncio
async def test_rest_adapter_open_stream_strips_penalty_on_400():
    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "presence_penalty" in body or "frequency_penalty" in body:
            return httpx.Response(
                status_code=400,
                json={"error": {"message": "Penalty is not enabled for this model"}},
            )
        sse = (
            'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
            '"model":"gemini-3.5-flash-lite","choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            headers={"content-type": "text/event-stream"},
            content=sse.encode("utf-8"),
        )

    adapter = RestAdapter(timeout_seconds=10.0)
    await adapter._client.aclose()
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
        first, gen = await adapter.open_stream(
            api_key="AIzaTest",
            model_spec=spec,
            request_body={
                "messages": [{"role": "user", "content": "hi"}],
                "presence_penalty": 0.2,
                "frequency_penalty": 0.1,
            },
            exposed_model="balanced",
        )
        chunks = [c async for c in gen]
        assert len(seen_payloads) == 2
        assert "presence_penalty" in seen_payloads[0]
        assert "presence_penalty" not in seen_payloads[1]
        assert "frequency_penalty" not in seen_payloads[1]
        assert '"content": "ok"' in first
        assert chunks[-1] == "data: [DONE]\n\n"
    finally:
        await adapter.aclose()


def test_responses_streaming_emits_function_call_events():
    class _ToolStreamRouter(GeminiRouter):
        async def route_chat_completion(self, request_body, *, client_auth=None):
            async def _sse() -> AsyncIterator[str]:
                yield 'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"get_weather","arguments":"{\\"city\\":"}}]}}]}\n\n'
                yield 'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"Hanoi\\"}"}}]}}]}\n\n'
                yield 'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n'
                yield "data: [DONE]\n\n"

            return RouteResponse(headers={"X-Router-Selected-Model": "gemini-3.5-flash-lite"}, stream=_sse())

    cfg = Settings(DB_PATH=":memory:", ROUTER_API_KEYS="sk-test")
    db = RouterDB(":memory:")
    gw = _ToolStreamRouter(cfg, db)
    with TestClient(create_app(settings=cfg, db=db, router=gw)) as client:
        resp = client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer sk-test"},
            json={
                "model": "balanced",
                "stream": True,
                "input": "What is the weather in Hanoi?",
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ],
            },
        )
        assert resp.status_code == 200
        text = resp.text
        assert "event: response.output_item.added" in text
        assert '"type": "function_call"' in text
        assert "event: response.function_call_arguments.delta" in text
        assert "event: response.function_call_arguments.done" in text
        assert "event: response.output_item.done" in text
        assert "event: response.completed" in text
        assert '"name": "get_weather"' in text
        assert '"arguments": "{\\"city\\":\\"Hanoi\\"}"' in text


def test_db_optional_encryption_roundtrip_and_migration(tmp_path: Path):
    db_file = str(tmp_path / "keys.db")
    plain_key = "AIzaSecretPlaintextKey123456"

    # First open plaintext
    db1 = RouterDB(db_file)
    db1.add_key(plain_key, label="k1")
    db1.close()

    # Verify stored plaintext
    conn = sqlite3.connect(db_file)
    raw_before = conn.execute("SELECT api_key FROM api_keys WHERE label='k1'").fetchone()[0]
    conn.close()
    assert raw_before == plain_key

    # Reopen with ENCRYPTION_KEY -> migrates & decrypts transparently
    db2 = RouterDB(db_file, encryption_key="super-db-secret-key")
    rec = db2.list_keys()[0]
    assert rec.api_key == plain_key
    db2.add_key("AIzaSecondKey9876543210", label="k2")
    db2.close()

    conn = sqlite3.connect(db_file)
    raw_after = dict(conn.execute("SELECT label, api_key FROM api_keys").fetchall())
    conn.close()
    assert raw_after["k1"].startswith("enc:v1:")
    assert raw_after["k2"].startswith("enc:v1:")
    assert plain_key not in raw_after["k1"]

    # Wrong ENCRYPTION_KEY fails integrity check
    db_wrong = RouterDB(db_file, encryption_key="wrong-key")
    with pytest.raises(ValueError):
        db_wrong.list_keys()
    db_wrong.close()


class _FakeTrans:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeSC:
    def __init__(self, text: str, turn_complete: bool = True) -> None:
        self.output_transcription = _FakeTrans(text)
        self.turn_complete = turn_complete
        self.generation_complete = turn_complete
        self.interaction_status = None


class _FakeResUpdate:
    def __init__(self, handle: str) -> None:
        self.resumable = True
        self.new_handle = handle


class _FakeResp:
    def __init__(self, text: str, handle: str | None = None) -> None:
        self.server_content = _FakeSC(text)
        self.session_resumption_update = _FakeResUpdate(handle) if handle else None
        self.go_away = None


class _FakeWS:
    def __init__(self, reply: str, handle: str | None = None) -> None:
        self.reply = reply
        self.handle = handle
        self.sent: List[Any] = []

    async def send_client_content(self, *, turns, turn_complete=True):
        self.sent.append(turns)

    async def receive(self):
        yield _FakeResp(self.reply, handle=self.handle)


class _FakeCM:
    def __init__(self, ws: _FakeWS) -> None:
        self.ws = ws

    async def __aenter__(self):
        return self.ws

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeClient:
    def __init__(self, ws: _FakeWS, seen_handles: List[Any]) -> None:
        self._ws = ws
        self._seen_handles = seen_handles
        self.aio = self
        self.live = self

    def connect(self, *, model, config):
        sr = getattr(config, "session_resumption", None)
        self._seen_handles.append(getattr(sr, "handle", None) if sr else None)
        return _FakeCM(self._ws)


@pytest.mark.asyncio
async def test_live_resumption_handle_persists_across_adapter_restart(tmp_path: Path):
    db = RouterDB(str(tmp_path / "live.db"))
    spec = MODEL_CATALOG["gemini-3.8-live"]
    seen_handles: List[Any] = []

    # Adapter instance 1: fresh WS returns handle "h-restart-123"
    ws1 = _FakeWS("Hello one!", handle="h-restart-123")
    a1 = LiveWsAdapter(
        client_factory=lambda _: _FakeClient(ws1, seen_handles),
        db=db,
        enable_pool=True,
    )
    c1 = await a1.create_completion(
        api_key="AIzaKeyLive",
        model_spec=spec,
        request_body={"messages": [{"role": "user", "content": "Hi"}]},
        exposed_model="unlimited-live",
    )
    assert c1.payload["choices"][0]["message"]["content"] == "Hello one!"
    assert db.count_live_sessions() == 1
    await a1.aclose()

    # Adapter instance 2 (simulating process restart): reloads handle from SQLite and resumes!
    ws2 = _FakeWS("Hello two!", handle="h-restart-456")
    a2 = LiveWsAdapter(
        client_factory=lambda _: _FakeClient(ws2, seen_handles),
        db=db,
        enable_pool=True,
    )
    c2 = await a2.create_completion(
        api_key="AIzaKeyLive",
        model_spec=spec,
        request_body={
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello one!"},
                {"role": "user", "content": "Second turn"},
            ]
        },
        exposed_model="unlimited-live",
    )
    assert c2.payload["choices"][0]["message"]["content"] == "Hello two!"
    assert seen_handles == [None, "h-restart-123"]
    assert a2.pool_stats()["ws_resumed_hits"] == 1
    await a2.aclose()
    db.close()
