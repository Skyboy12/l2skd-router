"""Tests for prefix-sticky cache affinity routing, cached_tokens telemetry, and extra_body passthrough."""

from __future__ import annotations

import time
from typing import Any, Dict

from fastapi.testclient import TestClient

from l2skd_router.adapters.base import UpstreamCompletion
from l2skd_router.adapters.rest_adapter import _extract_cached_tokens, prepare_rest_payload
from l2skd_router.config import MODEL_CATALOG, Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app
from l2skd_router.router import GeminiRouter


class FakeRestAdapter:
    async def aclose(self) -> None:
        pass

    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        cached = 80 if len(request_body.get("messages", [])) >= 2 else 0
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-cache-test",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": exposed_model,
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "total_tokens": 110,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            },
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            cached_tokens=cached,
            raw_model=model_spec.id,
        )

    async def open_stream(self, *, api_key, model_spec, request_body, exposed_model, on_complete=None):
        ev = 'data: {"id":"s1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}\n\n'

        async def _gen():
            yield ev
            yield "data: [DONE]\n\n"
            if on_complete:
                on_complete(100, 12, 75)

        return ev, _gen()


def _make_app() -> tuple[TestClient, RouterDB]:
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-cache-test",
        ADMIN_TOKEN="adm-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        ENABLE_CACHE_AFFINITY=True,
        CACHE_AFFINITY_TTL_SECONDS=600,
        LB_STRATEGY="round_robin",
        ENABLE_MODEL_ROUND_ROBIN=True,
    )
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyAlpha11111111", label="k1")
    db.add_key("AIzaKeyBeta222222222", label="k2")
    db.add_key("AIzaKeyGamma33333333", label="k3")
    gw = GeminiRouter(cfg, db, rest_adapter=FakeRestAdapter())
    app = create_app(settings=cfg, db=db, router=gw)
    return TestClient(app), db


def test_multiturn_same_prefix_pins_to_same_key_and_model():
    client, db = _make_app()
    auth = {"Authorization": "Bearer sk-cache-test"}
    with client:
        r1 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "balanced",
                "messages": [
                    {"role": "system", "content": "You are session A assistant."},
                    {"role": "user", "content": "Hello session A"},
                ],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["X-Router-Cache-Affinity"] == "miss"
        k1 = r1.headers["X-Router-Key"]
        m1 = r1.headers["X-Router-Selected-Model"]

        # Turn 2 with same prefix must hit the exact same (key, model)
        r2 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "balanced",
                "messages": [
                    {"role": "system", "content": "You are session A assistant."},
                    {"role": "user", "content": "Hello session A"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Follow-up turn 2"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["X-Router-Cache-Affinity"] == "hit"
        assert r2.headers["X-Router-Key"] == k1
        assert r2.headers["X-Router-Selected-Model"] == m1

        # Distinct conversation still round-robins to a different key
        r3 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "balanced",
                "messages": [
                    {"role": "system", "content": "You are session B assistant."},
                    {"role": "user", "content": "Hello session B"},
                ],
            },
        )
        assert r3.status_code == 200
        assert r3.headers["X-Router-Cache-Affinity"] == "miss"
        assert r3.headers["X-Router-Key"] != k1
    db.close()


def test_failover_repins_when_pinned_slot_in_cooldown():
    client, db = _make_app()
    auth = {"Authorization": "Bearer sk-cache-test"}
    with client:
        body: Dict[str, Any] = {
            "model": "balanced",
            "messages": [
                {"role": "system", "content": "Persistent system prompt."},
                {"role": "user", "content": "First turn"},
            ],
        }
        r1 = client.post("/v1/chat/completions", headers=auth, json=body)
        assert r1.status_code == 200
        k1 = r1.headers["X-Router-Key"]
        m1 = r1.headers["X-Router-Selected-Model"]

        # Cool down the pinned (key, model)
        pinned_key = [k for k in db.list_keys() if k.label == k1][0]
        db.set_cooldown(pinned_key.id, m1, "rpm_limited", time.time() + 60.0)

        r2 = client.post("/v1/chat/completions", headers=auth, json=body)
        assert r2.status_code == 200
        assert r2.headers["X-Router-Cache-Affinity"] == "miss"
        k2 = r2.headers["X-Router-Key"]
        m2 = r2.headers["X-Router-Selected-Model"]
        assert (k2, m2) != (k1, m1)

        # Subsequent request hits the newly re-pinned slot
        r3 = client.post("/v1/chat/completions", headers=auth, json=body)
        assert r3.status_code == 200
        assert r3.headers["X-Router-Cache-Affinity"] == "hit"
        assert (r3.headers["X-Router-Key"], r3.headers["X-Router-Selected-Model"]) == (k2, m2)
    db.close()


def test_tiny_single_turn_does_not_pin():
    client, db = _make_app()
    auth = {"Authorization": "Bearer sk-cache-test"}
    with client:
        r1 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "balanced", "messages": [{"role": "user", "content": "ping"}]},
        )
        r2 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "balanced", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert r1.headers["X-Router-Cache-Affinity"] == "off"
        assert r2.headers["X-Router-Cache-Affinity"] == "off"
        assert r1.headers["X-Router-Key"] != r2.headers["X-Router-Key"]
    db.close()


def test_prepare_rest_payload_passthrough_extra_body_and_cached_content():
    spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
    payload = prepare_rest_payload(
        {
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Summarize"}],
            "extra_body": {"google": {"cached_content": "cachedContents/abc123"}},
            "google": {"thinking_config": {"thinking_budget": 0}},
            "cached_content": "cachedContents/top456",
        },
        spec,
        stream=False,
    )
    assert payload["extra_body"] == {"google": {"cached_content": "cachedContents/abc123"}}
    assert payload["google"] == {"thinking_config": {"thinking_budget": 0}}
    assert payload["cached_content"] == "cachedContents/top456"


def test_cached_tokens_telemetry_in_metrics_and_prometheus():
    assert _extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 42}}) == 42
    assert _extract_cached_tokens({"cached_tokens": 17}) == 17
    assert _extract_cached_tokens({"total_cached_tokens": 9}) == 9

    client, db = _make_app()
    auth = {"Authorization": "Bearer sk-cache-test"}
    adm = {"X-Admin-Token": "adm-secret"}
    with client:
        r1 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "balanced",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q1"},
                ],
            },
        )
        assert r1.status_code == 200

        # Streaming request records cached_tokens via on_complete callback
        rs = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "balanced",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "q2"},
                ],
            },
        )
        assert rs.status_code == 200
        assert "data: [DONE]" in rs.text

        metrics = client.get("/admin/api/metrics", headers=adm).json()
        assert metrics["cached_tokens"] == 155  # 80 + 75
        assert metrics["prompt_tokens"] == 200  # 100 + 100
        assert metrics["cache_hit_rate"] == 77.5

        prom = client.get("/metrics", headers=adm).text
        assert 'l2skd_tokens_24h{type="cached"} 155' in prom
        assert "l2skd_cache_hit_rate_24h 77.5" in prom
        assert "l2skd_cache_affinity_entries 2" in prom
    db.close()
