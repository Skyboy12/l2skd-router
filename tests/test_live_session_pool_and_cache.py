"""Tests for stateful Live WS session pool, resumption, compression, REST polish, and ResponseCache."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from l2skd_router.adapters.base import UpstreamCompletion
from l2skd_router.adapters.live_ws_adapter import LiveWsAdapter, build_live_config
from l2skd_router.adapters.rest_adapter import prepare_rest_payload
from l2skd_router.config import MODEL_CATALOG, Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app
from l2skd_router.router import GeminiRouter


class _FakeSession:
    def __init__(self, script: List[Dict[str, Any]], log_list: List[Dict[str, Any]], sess_id: int) -> None:
        self._script = script
        self._log = log_list
        self._sess_id = sess_id
        self._turn_idx = 0
        self.closed = False

    async def send_client_content(self, *, turns, turn_complete):
        self._log.append({"sess_id": self._sess_id, "turns": turns, "turn_complete": turn_complete})

    async def receive(self):
        step = self._script[min(self._turn_idx, len(self._script) - 1)]
        self._turn_idx += 1
        yield SimpleNamespace(
            session_resumption_update=step.get("resumption"),
            go_away=step.get("go_away"),
            server_content=SimpleNamespace(
                output_transcription=SimpleNamespace(text=step["text"]),
                turn_complete=True,
                generation_complete=True,
                interaction_status=None,
            ),
        )

    async def close(self):
        self.closed = True


class _FakeClient:
    def __init__(self, script_per_session: List[List[Dict[str, Any]]]) -> None:
        self.connects: List[Dict[str, Any]] = []
        self.sent: List[Dict[str, Any]] = []
        self._scripts = script_per_session
        self.sessions: List[_FakeSession] = []

        def _connect(**kwargs):
            idx = len(self.connects)
            self.connects.append(kwargs)
            script = self._scripts[min(idx, len(self._scripts) - 1)]
            sess = _FakeSession(script, self.sent, idx)
            self.sessions.append(sess)

            class _CM:
                async def __aenter__(self_cm):
                    return sess

                async def __aexit__(self_cm, *args):
                    sess.closed = True
                    return False

            return _CM()

        self.aio = SimpleNamespace(live=SimpleNamespace(connect=_connect))


def test_build_live_config_sets_resumption_and_compression():
    spec = MODEL_CATALOG["gemini-4-live"]
    cfg = build_live_config(
        spec,
        "sys",
        has_history=False,
        resumption_handle="hdl-123",
        enable_session_resumption=True,
        enable_compression=True,
    )
    assert cfg.session_resumption is not None
    assert cfg.session_resumption.handle == "hdl-123"
    assert cfg.context_window_compression is not None
    assert cfg.context_window_compression.sliding_window is not None


@pytest.mark.asyncio
async def test_live_ws_warm_reuse_sends_only_delta():
    fake = _FakeClient(
        [
            [
                {"text": "OK MANGO42"},
                {"text": "Your code is MANGO42"},
            ]
        ]
    )
    adapter = LiveWsAdapter(client_factory=lambda _: fake, idle_ttl_seconds=120.0)
    spec = MODEL_CATALOG["gemini-4-live"]

    c1 = await adapter.create_completion(
        api_key="k-1",
        model_spec=spec,
        request_body={
            "messages": [
                {"role": "system", "content": "Helper"},
                {"role": "user", "content": "Remember MANGO42"},
            ]
        },
        exposed_model="unlimited-live",
    )
    assert c1.extra["live_mode"] == "ws_fresh"
    assert len(fake.connects) == 1
    assert not fake.sessions[0].closed

    c2 = await adapter.create_completion(
        api_key="k-1",
        model_spec=spec,
        request_body={
            "messages": [
                {"role": "system", "content": "Helper"},
                {"role": "user", "content": "Remember MANGO42"},
                {"role": "assistant", "content": "OK MANGO42"},
                {"role": "user", "content": "What was the code?"},
            ]
        },
        exposed_model="unlimited-live",
    )
    assert c2.extra["live_mode"] == "ws_warm"
    assert len(fake.connects) == 1  # Same open WS reused!
    assert len(fake.sent[1]["turns"]) == 1  # Delta-only turn sent
    assert fake.sent[1]["turns"][0]["parts"][0]["text"] == "What was the code?"
    assert c2.cached_tokens > 0
    assert adapter.pool_stats()["ws_warm_hits"] == 1
    await adapter.aclose()


@pytest.mark.asyncio
async def test_live_ws_goaway_closes_and_resumes_with_handle():
    fake = _FakeClient(
        [
            [
                {
                    "text": "Saved!",
                    "resumption": SimpleNamespace(resumable=True, new_handle="resume-tok-99"),
                    "go_away": SimpleNamespace(time_left="10s"),
                }
            ],
            [
                {"text": "Resumed reply!"},
            ],
        ]
    )
    adapter = LiveWsAdapter(client_factory=lambda _: fake, idle_ttl_seconds=120.0)
    spec = MODEL_CATALOG["gemini-4-live"]

    c1 = await adapter.create_completion(
        api_key="k-1",
        model_spec=spec,
        request_body={"messages": [{"role": "user", "content": "Start session"}]},
        exposed_model="unlimited-live",
    )
    assert c1.extra["live_mode"] == "ws_fresh"
    assert fake.sessions[0].closed  # GoAway closed WS cleanly

    c2 = await adapter.create_completion(
        api_key="k-1",
        model_spec=spec,
        request_body={
            "messages": [
                {"role": "user", "content": "Start session"},
                {"role": "assistant", "content": "Saved!"},
                {"role": "user", "content": "Continue"},
            ]
        },
        exposed_model="unlimited-live",
    )
    assert c2.extra["live_mode"] == "ws_resumed"
    assert len(fake.connects) == 2
    assert fake.connects[1]["config"].session_resumption.handle == "resume-tok-99"
    assert len(fake.sent[1]["turns"]) == 1
    assert c2.cached_tokens > 0
    await adapter.aclose()


def test_prepare_rest_payload_canonicalizes_system_and_injects_stream_usage():
    gem_spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
    payload = prepare_rest_payload(
        {
            "messages": [
                {"role": "user", "content": "u1"},
                {"role": "system", "content": "s1"},
                {"role": "assistant", "content": "a1"},
                {"role": "developer", "content": "s2"},
            ]
        },
        gem_spec,
        stream=True,
    )
    assert [m["role"] for m in payload["messages"]] == ["system", "developer", "user", "assistant"]
    assert payload["stream_options"] == {"include_usage": True}

    gemma_spec = MODEL_CATALOG["gemma-4-31b-it"]
    gemma_payload = prepare_rest_payload(
        {"messages": [{"role": "user", "content": "hi"}]},
        gemma_spec,
        stream=True,
    )
    assert "stream_options" not in gemma_payload


def test_embeddings_response_cache_bypass_and_flush():
    calls = {"count": 0}

    class FakeEmbed:
        async def aclose(self):
            pass

        async def create_embeddings(self, *, api_key, model_id, request_body):
            calls["count"] += 1
            return UpstreamCompletion(
                payload={
                    "object": "list",
                    "model": model_id,
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 5, "total_tokens": 5},
                },
                prompt_tokens=5,
                total_tokens=5,
                raw_model=model_id,
            )

    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-rc-test",
        ADMIN_TOKEN="adm-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        ENABLE_RESPONSE_CACHE=True,
    )
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyEmbed11111111", label="emb1")
    gw = GeminiRouter(cfg, db, embeddings_adapter=FakeEmbed())
    app = create_app(settings=cfg, db=db, router=gw)
    auth = {"Authorization": "Bearer sk-rc-test"}
    adm = {"X-Admin-Token": "adm-secret"}

    with TestClient(app) as client:
        r1 = client.post(
            "/v1/embeddings",
            headers=auth,
            json={"model": "gemini-embedding-2", "input": "hello world"},
        )
        assert r1.status_code == 200
        assert r1.headers["X-Router-Response-Cache"] == "miss"
        assert calls["count"] == 1

        # 2nd identical call hits cache without calling upstream
        r2 = client.post(
            "/v1/embeddings",
            headers=auth,
            json={"model": "gemini-embedding-2", "input": "hello world"},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Router-Response-Cache"] == "hit"
        assert calls["count"] == 1

        # Cache-Control: no-cache bypasses cache
        r3 = client.post(
            "/v1/embeddings",
            headers={**auth, "Cache-Control": "no-cache"},
            json={"model": "gemini-embedding-2", "input": "hello world"},
        )
        assert r3.status_code == 200
        assert r3.headers["X-Router-Response-Cache"] == "bypass"
        assert calls["count"] == 2

        # Flush endpoint clears caches
        fl = client.post("/admin/api/cache/clear", headers=adm)
        assert fl.status_code == 200
        assert fl.json()["cleared"] is True
        assert fl.json()["response_cache_entries"] == 1

        # Prometheus metrics reflect cache hits/misses
        prom = client.get("/metrics", headers=adm).text
        assert "l2skd_response_cache_hits_total 1" in prom
        assert "l2skd_response_cache_misses_total 1" in prom
    db.close()
