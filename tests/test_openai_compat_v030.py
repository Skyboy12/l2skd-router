"""Tests for v0.3.0 complete OpenAI-compatible API suite."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from l2skd_router.adapters.base import UpstreamCompletion
from l2skd_router.adapters.rest_adapter import prepare_rest_payload
from l2skd_router.config import MODEL_CATALOG, Settings
from l2skd_router.db import RouterDB
from l2skd_router.main import create_app
from l2skd_router.router import GeminiRouter


class _FakeRest:
    def __init__(self) -> None:
        self.last_req: Dict[str, Any] = {}

    async def aclose(self) -> None:
        pass

    async def create_completion(self, *, api_key, model_spec, request_body, exposed_model):
        self.last_req = request_body
        msgs = request_body.get("messages") or []
        tools = request_body.get("tools")
        if tools and any("weather" in str(m.get("content", "")).lower() for m in msgs):
            return UpstreamCompletion(
                payload={
                    "id": "chatcmpl-tc-1",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": exposed_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_abc123",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": '{"city":"Hanoi"}'},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
                prompt_tokens=12,
                completion_tokens=8,
                total_tokens=20,
                raw_model=model_spec.id,
            )

        last_user = next((str(m.get("content", "")) for m in reversed(msgs) if m.get("role") == "user"), "")
        reply = f"echo:{len(msgs)}:{last_user[:40]}"
        return UpstreamCompletion(
            payload={
                "id": "chatcmpl-v030",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": exposed_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            cached_tokens=4,
            raw_model=model_spec.id,
        )

    async def open_stream(self, *, api_key, model_spec, request_body, exposed_model, on_complete=None):
        ev1 = 'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}\n\n'
        ev2 = 'data: {"id":"c1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"lo!"},"finish_reason":"stop"}]}\n\n'

        async def _gen():
            yield ev1
            yield ev2
            yield "data: [DONE]\n\n"
            if on_complete:
                on_complete(10, 2, 0)

        return ev1, _gen()


class _FakeAudio:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    async def synthesize_speech(self, *, api_key, model_id, text, voice, response_format, instructions):
        self.calls.append({"model_id": model_id, "text": text, "voice": voice, "fmt": response_format})
        return b"RIFFfakewavbytes", "audio/wav"


class _FakeEmbed:
    async def aclose(self) -> None:
        pass

    async def create_embeddings(self, *, api_key, model_id, request_body):
        return UpstreamCompletion(
            payload={
                "object": "list",
                "model": model_id,
                "data": [{"object": "embedding", "index": 0, "embedding": [0.5, 0.5]}],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
            prompt_tokens=3,
            total_tokens=3,
            raw_model=model_id,
        )


def _make_app():
    cfg = Settings(
        DB_PATH=":memory:",
        ROUTER_API_KEYS="sk-v030",
        ADMIN_TOKEN="adm-secret",
        GEMINI_API_KEY="",
        GEMINI_API_KEYS="",
        ENABLE_RESPONSE_CACHE=True,
    )
    db = RouterDB(":memory:")
    db.add_key("AIzaKeyV030Test11111", label="k1")
    rest = _FakeRest()
    audio = _FakeAudio()
    gw = GeminiRouter(cfg, db, rest_adapter=rest, live_adapter=rest, audio_adapter=audio, embeddings_adapter=_FakeEmbed())
    app = create_app(settings=cfg, db=db, router=gw)
    return TestClient(app), db, rest, audio


def test_responses_api_chain_stream_tools_and_delete():
    client, db, _, _ = _make_app()
    auth = {"Authorization": "Bearer sk-v030"}
    with client:
        # Turn 1 non-stream
        r1 = client.post(
            "/v1/responses",
            headers=auth,
            json={"model": "balanced", "instructions": "Be brief.", "input": "hello"},
        )
        assert r1.status_code == 200, r1.text
        d1 = r1.json()
        assert d1["object"] == "response"
        assert d1["status"] == "completed"
        assert d1["usage"]["input_tokens_details"]["cached_tokens"] == 4
        rid1 = d1["id"]

        # GET /v1/responses/{id}
        g = client.get(f"/v1/responses/{rid1}", headers=auth)
        assert g.status_code == 200
        assert g.json()["id"] == rid1

        # Turn 2 chaining previous_response_id
        r2 = client.post(
            "/v1/responses",
            headers=auth,
            json={"model": "balanced", "previous_response_id": rid1, "input": "turn2"},
        )
        assert r2.status_code == 200, r2.text
        d2 = r2.json()
        assert d2["previous_response_id"] == rid1
        assert "echo:4:turn2" in d2["output_text"]

        # Tool calling via Responses API
        rt = client.post(
            "/v1/responses",
            headers=auth,
            json={
                "model": "balanced",
                "input": "What is the weather in Hanoi?",
                "tools": [{"type": "function", "name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}],
            },
        )
        assert rt.status_code == 200, rt.text
        fc_items = [it for it in rt.json()["output"] if it["type"] == "function_call"]
        assert len(fc_items) == 1
        assert fc_items[0]["name"] == "get_weather"

        # Streaming SSE
        rs = client.post(
            "/v1/responses",
            headers=auth,
            json={"model": "balanced", "stream": True, "input": "stream me"},
        )
        assert rs.status_code == 200
        assert "event: response.created" in rs.text
        assert "event: response.output_text.delta" in rs.text
        assert "event: response.completed" in rs.text
        assert "Hello!" in rs.text

        # DELETE
        dl = client.delete(f"/v1/responses/{rid1}", headers=auth)
        assert dl.status_code == 200 and dl.json()["deleted"] is True
        assert client.get(f"/v1/responses/{rid1}", headers=auth).status_code == 404
    db.close()


def test_completions_endpoint_fim_echo_and_stream():
    client, db, _, _ = _make_app()
    auth = {"Authorization": "Bearer sk-v030"}
    with client:
        r = client.post(
            "/v1/completions",
            headers=auth,
            json={"model": "balanced", "prompt": "def add(a, b):\n    ", "suffix": "\n    return c", "echo": True},
        )
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["object"] == "text_completion"
        assert d["choices"][0]["text"].startswith("def add(a, b):\n    ")

        rs = client.post(
            "/v1/completions",
            headers=auth,
            json={"model": "balanced", "prompt": "hi", "stream": True},
        )
        assert rs.status_code == 200
        assert '"object": "text_completion"' in rs.text
        assert "data: [DONE]" in rs.text
    db.close()


def test_audio_speech_tts_and_cache():
    client, db, _, audio = _make_app()
    auth = {"Authorization": "Bearer sk-v030"}
    with client:
        r1 = client.post(
            "/v1/audio/speech",
            headers=auth,
            json={"model": "tts-1", "input": "Xin chao", "voice": "alloy", "response_format": "wav"},
        )
        assert r1.status_code == 200
        assert r1.content == b"RIFFfakewavbytes"
        assert r1.headers["X-Router-Response-Cache"] == "miss"
        assert len(audio.calls) == 1
        assert audio.calls[0]["model_id"] == "gemini-3.8-flash-lite-tts"

        # 2nd identical call hits cache
        r2 = client.post(
            "/v1/audio/speech",
            headers=auth,
            json={"model": "tts-1", "input": "Xin chao", "voice": "alloy", "response_format": "wav"},
        )
        assert r2.status_code == 200
        assert r2.headers["X-Router-Response-Cache"] == "hit"
        assert len(audio.calls) == 1
    db.close()


def test_rest_payload_forwards_penalties_logprobs_and_legacy_functions():
    spec = MODEL_CATALOG["gemini-3.5-flash-lite"]
    payload = prepare_rest_payload(
        {
            "messages": [{"role": "user", "content": "hi"}],
            "presence_penalty": 0.4,
            "frequency_penalty": 0.2,
            "logprobs": True,
            "top_logprobs": 3,
            "functions": [{"name": "lookup", "parameters": {"type": "object"}}],
            "function_call": {"name": "lookup"},
        },
        spec,
        stream=False,
    )
    assert payload["presence_penalty"] == 0.4
    assert payload["frequency_penalty"] == 0.2
    assert payload["logprobs"] is True
    assert payload["top_logprobs"] == 3
    assert payload["tools"] == [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    assert payload["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}


def test_ada_alias_and_unknown_model_fallback_toggle():
    client, db, _, _ = _make_app()
    auth = {"Authorization": "Bearer sk-v030"}
    adm = {"X-Admin-Token": "adm-secret"}
    with client:
        re = client.post(
            "/v1/embeddings",
            headers=auth,
            json={"model": "text-embedding-ada-002", "input": "hello"},
        )
        assert re.status_code == 200
        assert re.json()["model"] == "gemini-embedding-2"

        # Dated OpenAI model matches prefix alias
        rp = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "gpt-4o-2024-11-20", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rp.status_code == 200

        # Truly unknown model returns 404 when fallback toggle is off
        r404 = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "my-custom-local-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r404.status_code == 404

        # Enable fallback_unknown_model_to_auto -> routes to auto
        assert client.patch("/admin/api/config", headers=adm, json={"fallback_unknown_model_to_auto": True}).status_code == 200
        rok = client.post(
            "/v1/chat/completions",
            headers=auth,
            json={"model": "my-custom-local-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert rok.status_code == 200
    db.close()
