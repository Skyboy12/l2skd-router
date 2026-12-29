from fastapi.testclient import TestClient

from l2skd_router.adapters.base import UpstreamCompletion
from l2skd_router.config import Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app
from l2skd_router.router import GeminiRouter


class StubRest:
    async def aclose(self):
        pass

    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 12345,
                "model": exposed_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            raw_model=model_spec.id,
        )

    async def open_stream(self, *, api_key, model_spec, request_body, exposed_model, on_complete=None):
        ev = 'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'

        async def _gen():
            yield ev
            yield "data: [DONE]\n\n"
            if on_complete:
                on_complete(3, 1)

        return ev, _gen()


class StubLive:
    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-live-1",
                "object": "chat.completion",
                "created": 12345,
                "model": exposed_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "Live Hello!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            },
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
            raw_model=model_spec.id,
        )

    async def open_stream(self, *, api_key, model_spec, request_body, exposed_model, on_complete=None):
        ev = 'data: {"id":"l1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}\n\n'

        async def _gen():
            yield ev
            yield "data: [DONE]\n\n"

        return ev, _gen()


def _make_client():
    settings = Settings(
        ROUTER_API_KEYS="sk-test-123",
        ADMIN_TOKEN="adm-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        ENABLE_DECISION_CLASSIFIER=False,
    )
    db = RouterDB(":memory:")
    db.add_key("AIzaTestKey1234567890", label="test-key")
    gw = GeminiRouter(settings, db, rest_adapter=StubRest(), live_adapter=StubLive())
    app = create_app(settings=settings, db=db, router=gw)
    return TestClient(app), db


def test_health_and_auth_and_chat_and_admin():
    client, db = _make_client()
    with client:
        assert client.get("/health").status_code == 200
        # Missing client key -> 401 OpenAI format
        r401 = client.get("/v1/models")
        assert r401.status_code == 401
        assert "error" in r401.json()

        auth = {"Authorization": "Bearer sk-test-123"}
        rmodels = client.get("/v1/models", headers=auth)
        assert rmodels.status_code == 200
        ids = {m["id"] for m in rmodels.json()["data"]}
        assert {"auto", "fast", "balanced", "smart", "unlimited-live", "gemma-4-31b-it"}.issubset(ids)

        # Plain-text low prompt on auto -> prefers unlimited-live
        rchat = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rchat.status_code == 200
        assert rchat.json()["choices"][0]["message"]["content"] == "Live Hello!"
        assert rchat.headers["X-Router-Selected-Model"] in (
            "gemini-4-live",
            "gemini-3.8-live",
            "gemini-3.8-live-extended-thinking",
            "gemini-3.1-flash-live-preview",
            "gemini-2.5-flash-native-audio-preview-12-2025",
        )
        assert rchat.headers["X-Router-Transport"] == "live-ws"

        # Requests with tools / json_schema / image_url MUST skip unlimited-live
        balanced_models = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
        rtools = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
            },
        )
        assert rtools.status_code == 200
        assert rtools.headers["X-Router-Transport"] == "rest"
        assert rtools.headers["X-Router-Selected-Model"] in balanced_models

        rjson = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "hi"}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
            },
        )
        assert rjson.status_code == 200
        assert rjson.headers["X-Router-Transport"] == "rest"
        assert rjson.headers["X-Router-Selected-Model"] in balanced_models

        rimg = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={
                "model": "auto",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                    ],
                }],
            },
        )
        assert rimg.status_code == 200
        assert rimg.headers["X-Router-Transport"] == "rest"
        assert rimg.headers["X-Router-Selected-Model"] in balanced_models

        rstream = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "fast", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rstream.status_code == 200
        assert "data: [DONE]" in rstream.text

        # Admin protection
        assert client.get("/admin/api/status").status_code == 401
        radmin = client.get("/admin/api/status", headers={"X-Admin-Token": "adm-secret"})
        assert radmin.status_code == 200
        assert radmin.json()["active_keys"] == 1

        rpage = client.get("/admin")
        assert rpage.status_code == 200
        assert "L2SKD" in rpage.text
    db.close()
