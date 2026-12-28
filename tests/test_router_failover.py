import pytest

from l2skd_router.adapters.base import UpstreamCompletion, UpstreamError
from l2skd_router.config import Settings
from l2skd_router.db import RouterDB
from l2skd_router.router import GeminiRouter


class FakeRestAdapter:
    def __init__(self, fail_models=None):
        self.fail_models = fail_models or {}
        self.called = []

    async def aclose(self):
        pass

    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        self.called.append(model_spec.id)
        if model_spec.id in self.fail_models:
            raise self.fail_models[model_spec.id]
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": exposed_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"ok:{model_spec.id}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            },
            prompt_tokens=5,
            completion_tokens=5,
            total_tokens=10,
            raw_model=model_spec.id,
        )

    async def open_stream(self, **kwargs):
        raise NotImplementedError


class FakeLiveAdapter:
    def __init__(self, fail_all=False):
        self.fail_all = fail_all
        self.called = []

    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        self.called.append(model_spec.id)
        if self.fail_all:
            raise UpstreamError("ws down", status_code=503, retryable=True)
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-live",
                "object": "chat.completion",
                "created": 1,
                "model": exposed_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": f"live:{model_spec.id}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
            },
            prompt_tokens=5,
            completion_tokens=5,
            total_tokens=10,
            raw_model=model_spec.id,
        )

    async def open_stream(self, **kwargs):
        raise NotImplementedError


class FakeEmbeddingsAdapter:
    def __init__(self, fail=False):
        self.fail = fail
        self.called = []

    async def aclose(self):
        pass

    async def create_embeddings(self, *, api_key, model_id, request_body):
        self.called.append(model_id)
        if self.fail:
            raise UpstreamError("rate limited", status_code=429, retryable=True, raw_body="PerMinute")
        return UpstreamCompletion(
            payload={"object": "list", "model": model_id, "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]},
            prompt_tokens=3,
            total_tokens=3,
            raw_model=model_id,
        )


@pytest.mark.asyncio
async def test_fast_prefers_unlimited_live_then_falls_back_to_rest():
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1234567890", label="k1")
    settings = Settings(ENABLE_DECISION_CLASSIFIER=False, ENABLE_LIVE_FALLBACK=True)

    # 1) Plain text prefers live-ws first
    rest = FakeRestAdapter()
    live = FakeLiveAdapter(fail_all=False)
    gw = GeminiRouter(settings, db, rest_adapter=rest, live_adapter=live)
    resp = await gw.route_chat_completion({"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
    assert resp.headers["X-Router-Transport"] == "live-ws"
    assert resp.headers["X-Router-Selected-Model"] == "gemini-4-live"
    assert len(rest.called) == 0

    # 2) If live-ws fails, falls back to gemma-4-31b-it -> gemini-3.5-flash-lite
    live_fail = FakeLiveAdapter(fail_all=True)
    gw2 = GeminiRouter(settings, db, rest_adapter=rest, live_adapter=live_fail)
    resp2 = await gw2.route_chat_completion({"model": "fast", "messages": [{"role": "user", "content": "hi"}]})
    assert resp2.headers["X-Router-Transport"] == "rest"
    assert resp2.headers["X-Router-Selected-Model"] == "gemma-4-31b-it"
    db.close()


@pytest.mark.asyncio
async def test_tools_json_vision_never_hit_live_ws():
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1234567890", label="k1")
    settings = Settings(ENABLE_DECISION_CLASSIFIER=False, ENABLE_LIVE_FALLBACK=True)
    rest = FakeRestAdapter()
    live = FakeLiveAdapter()
    gw = GeminiRouter(settings, db, rest_adapter=rest, live_adapter=live)

    for body in (
        {
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        },
        {
            "model": "fast",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}},
        },
        {
            "model": "auto",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                ],
            }],
        },
    ):
        resp = await gw.route_chat_completion(body)
        assert resp.headers["X-Router-Transport"] == "rest"
    assert live.called == []
    db.close()


@pytest.mark.asyncio
async def test_embeddings_never_cross_fallback():
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyOne1234567890", label="k1")
    settings = Settings()
    emb = FakeEmbeddingsAdapter(fail=True)
    gw = GeminiRouter(settings, db, embeddings_adapter=emb)

    with pytest.raises(UpstreamError):
        await gw.route_embeddings({"model": "gemini-embedding-2", "input": "hello"})

    # Must NEVER try gemini-embedding-001 as fallback!
    assert emb.called == ["gemini-embedding-2"]
    db.close()
