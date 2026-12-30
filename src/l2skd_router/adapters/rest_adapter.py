"""Async REST adapter calling Gemini OpenAI-compatible Chat Completions endpoint."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import httpx

from ..config import GEMINI_OPENAI_BASE_URL, ModelSpec
from .base import UpstreamCompletion, UpstreamError


def _fold_system_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Folds system/developer messages into the first user message for Gemma models."""
    system_parts: List[str] = []
    other: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "")
        if role in ("system", "developer"):
            content = msg.get("content", "")
            if isinstance(content, str) and content.strip():
                system_parts.append(content.strip())
            elif isinstance(content, list):
                texts = [
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                if texts:
                    system_parts.append("\n".join(texts))
        else:
            other.append(dict(msg))

    if not system_parts:
        return other

    prefix = "System instructions:\n" + "\n\n".join(system_parts) + "\n\n"
    for msg in other:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                msg["content"] = prefix + content
            elif isinstance(content, list):
                msg["content"] = [{"type": "text", "text": prefix}] + content
            return other

    return [{"role": "user", "content": prefix.strip()}] + other


def _extract_cached_tokens(usage: Dict[str, Any]) -> int:
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return max(0, int(details.get("cached_tokens") or 0))
    if usage.get("cached_tokens") is not None:
        return max(0, int(usage.get("cached_tokens") or 0))
    if usage.get("total_cached_tokens") is not None:
        return max(0, int(usage.get("total_cached_tokens") or 0))
    return 0


def _canonicalize_system_prefix(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Groups system/developer messages cleanly at the front to maximize implicit cache hits."""
    sys_msgs: List[Dict[str, Any]] = []
    other_msgs: List[Dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") in ("system", "developer"):
            sys_msgs.append(msg)
        else:
            other_msgs.append(msg)
    return sys_msgs + other_msgs if sys_msgs else other_msgs


def prepare_rest_payload(
    request_body: Dict[str, Any],
    model_spec: ModelSpec,
    *,
    stream: bool,
) -> Dict[str, Any]:
    """Prepares a Gemini OpenAI-compatible chat/completions payload."""
    payload: Dict[str, Any] = {
        "model": model_spec.id,
        "messages": [dict(m) for m in request_body.get("messages", [])],
        "stream": stream,
    }

    # Copy safe common parameters
    for key in (
        "temperature",
        "top_p",
        "stop",
        "seed",
        "n",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
    ):
        if request_body.get(key) is not None:
            payload[key] = request_body[key]

    max_tok = request_body.get("max_completion_tokens") or request_body.get("max_tokens")
    if max_tok is not None:
        payload["max_tokens"] = max_tok

    if model_spec.supports_tools:
        if request_body.get("tools"):
            payload["tools"] = request_body["tools"]
        elif request_body.get("functions"):
            # Legacy OpenAI functions -> tools conversion
            payload["tools"] = [
                {"type": "function", "function": fn}
                for fn in request_body["functions"]
                if isinstance(fn, dict)
            ]
        if request_body.get("tool_choice") is not None:
            payload["tool_choice"] = request_body["tool_choice"]
        elif request_body.get("function_call") is not None:
            fc = request_body["function_call"]
            if isinstance(fc, dict) and fc.get("name"):
                payload["tool_choice"] = {"type": "function", "function": {"name": fc["name"]}}
            else:
                payload["tool_choice"] = fc
        if request_body.get("parallel_tool_calls") is not None:
            payload["parallel_tool_calls"] = request_body["parallel_tool_calls"]

    if model_spec.supports_json_schema and request_body.get("response_format") is not None:
        payload["response_format"] = request_body["response_format"]

    if model_spec.supports_thinking and request_body.get("reasoning_effort"):
        payload["reasoning_effort"] = request_body["reasoning_effort"]

    if not model_spec.supports_system_role:
        payload["messages"] = _fold_system_messages(payload["messages"])
    else:
        payload["messages"] = _canonicalize_system_prefix(payload["messages"])

    if stream:
        if isinstance(request_body.get("stream_options"), dict):
            payload["stream_options"] = request_body["stream_options"]
        elif model_spec.supports_tools:
            # Auto-inject include_usage on Gemini models so streaming reports real cached_tokens
            payload["stream_options"] = {"include_usage": True}

    # Passthrough Gemini-specific extensions (e.g., extra_body.google.cached_content, thinking_config)
    if isinstance(request_body.get("extra_body"), dict):
        payload["extra_body"] = request_body["extra_body"]
    if isinstance(request_body.get("google"), dict):
        payload["google"] = request_body["google"]
    if isinstance(request_body.get("cached_content"), str) and request_body["cached_content"].strip():
        payload["cached_content"] = request_body["cached_content"].strip()

    return payload


def _classify_http_error(status: int, body_text: str) -> UpstreamError:
    msg = body_text[:600]
    try:
        parsed = json.loads(body_text)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict) and err.get("message"):
                msg = str(err["message"])
            elif isinstance(err, str):
                msg = err
        elif isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            err = parsed[0].get("error")
            if isinstance(err, dict) and err.get("message"):
                msg = str(err["message"])
    except Exception:
        pass

    retryable = status in (404, 408, 409, 429, 500, 502, 503, 504) or (
        status in (401, 403)
    )
    err_type = "rate_limit_error" if status == 429 else "upstream_error"
    if status in (401, 403):
        err_type = "authentication_error"
    elif status == 400:
        err_type = "invalid_request_error"
        retryable = False
    return UpstreamError(
        msg or f"HTTP {status} from Gemini REST API",
        status_code=status,
        retryable=retryable,
        raw_body=body_text[:1000],
        error_type=err_type,
    )


class RestAdapter:
    def __init__(self, timeout_seconds: float = 120.0) -> None:
        self.timeout_seconds = timeout_seconds
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds, connect=15.0),
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=30,
                keepalive_expiry=60.0,
            ),
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def create_completion(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
    ) -> UpstreamCompletion:
        url = f"{GEMINI_OPENAI_BASE_URL}/chat/completions"
        payload = prepare_rest_payload(request_body, model_spec, stream=False)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = await self._client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Network error contacting Gemini REST API: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc

        if resp.status_code == 400 and "penalty is not enabled" in resp.text.lower():
            stripped = {k: v for k, v in payload.items() if k not in ("presence_penalty", "frequency_penalty")}
            if len(stripped) != len(payload):
                resp = await self._client.post(url, headers=headers, json=stripped)

        if resp.status_code >= 400:
            raise _classify_http_error(resp.status_code, resp.text)

        data = resp.json()
        if not isinstance(data, dict):
            raise UpstreamError("Invalid JSON response from Gemini REST API", status_code=502)

        data.setdefault("id", f"chatcmpl-{uuid.uuid4().hex[:24]}")
        data.setdefault("object", "chat.completion")
        data.setdefault("created", int(time.time()))
        data["model"] = exposed_model

        usage = data.get("usage") or {}
        prompt_t = int(usage.get("prompt_tokens") or 0)
        comp_t = int(usage.get("completion_tokens") or 0)
        total_t = int(usage.get("total_tokens") or (prompt_t + comp_t))
        cached_t = _extract_cached_tokens(usage)
        return UpstreamCompletion(
            payload=data,
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
            cached_tokens=cached_t,
            raw_model=model_spec.id,
        )

    async def open_stream(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
        on_complete: Optional[Callable[..., None]] = None,
    ) -> Tuple[str, AsyncIterator[str]]:
        """Opens and primes an SSE stream. Raises UpstreamError before first yielded chunk."""
        url = f"{GEMINI_OPENAI_BASE_URL}/chat/completions"
        payload = prepare_rest_payload(request_body, model_spec, stream=True)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

        req = self._client.build_request("POST", url, headers=headers, json=payload)
        try:
            resp = await self._client.send(req, stream=True)
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Network error opening Gemini REST stream: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc

        if resp.status_code >= 400:
            body_bytes = await resp.aread()
            await resp.aclose()
            body_text = body_bytes.decode("utf-8", "replace")
            if resp.status_code == 400 and "penalty is not enabled" in body_text.lower():
                stripped = {
                    k: v
                    for k, v in payload.items()
                    if k not in ("presence_penalty", "frequency_penalty")
                }
                if len(stripped) != len(payload):
                    retry_req = self._client.build_request(
                        "POST", url, headers=headers, json=stripped
                    )
                    try:
                        resp = await self._client.send(retry_req, stream=True)
                    except httpx.HTTPError as exc:
                        raise UpstreamError(
                            f"Network error retrying Gemini REST stream: {exc}",
                            status_code=502,
                            retryable=True,
                            raw_body=str(exc),
                        ) from exc
                    if resp.status_code >= 400:
                        retry_bytes = await resp.aread()
                        await resp.aclose()
                        raise _classify_http_error(
                            resp.status_code, retry_bytes.decode("utf-8", "replace")
                        )
                else:
                    raise _classify_http_error(resp.status_code, body_text)
            else:
                raise _classify_http_error(resp.status_code, body_text)

        line_iter = resp.aiter_lines()
        usage_stats = {"prompt": 0, "completion": 0, "cached": 0}
        text_chars = 0
        client_wants_usage = bool((request_body.get("stream_options") or {}).get("include_usage"))

        def _rewrite_sse(line: str) -> Optional[str]:
            nonlocal text_chars
            if not line:
                return None
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw == "[DONE]":
                    return "data: [DONE]\n\n"
                try:
                    chunk = json.loads(raw)
                    if isinstance(chunk, dict):
                        chunk["model"] = exposed_model
                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            pt = int(usage.get("prompt_tokens") or 0)
                            ct = int(usage.get("completion_tokens") or 0)
                            cht = _extract_cached_tokens(usage)
                            if pt > 0:
                                usage_stats["prompt"] = pt
                            if ct > 0:
                                usage_stats["completion"] = ct
                            if cht > 0:
                                usage_stats["cached"] = cht
                            # Suppress synthetic usage-only chunk if client didn't request include_usage
                            if not client_wants_usage and not chunk.get("choices"):
                                return None
                        for ch in chunk.get("choices") or []:
                            delta = ch.get("delta") if isinstance(ch, dict) else None
                            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                                text_chars += len(delta["content"])
                        return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                except Exception:
                    return f"data: {raw}\n\n"
            return None

        # Prime stream until first valid SSE event
        first_event: Optional[str] = None
        try:
            async for line in line_iter:
                ev = _rewrite_sse(line)
                if ev is not None:
                    first_event = ev
                    break
        except httpx.HTTPError as exc:
            await resp.aclose()
            raise UpstreamError(
                f"Error reading first SSE chunk: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc

        if first_event is None:
            await resp.aclose()
            raise UpstreamError("Empty SSE stream from Gemini REST API", status_code=502)

        async def _generator() -> AsyncIterator[str]:
            saw_done = False
            try:
                if first_event == "data: [DONE]\n\n":
                    saw_done = True
                yield first_event
                async for line in line_iter:
                    ev = _rewrite_sse(line)
                    if ev is not None:
                        if ev == "data: [DONE]\n\n":
                            saw_done = True
                        yield ev
                if not saw_done:
                    yield "data: [DONE]\n\n"
            finally:
                await resp.aclose()
                if on_complete is not None:
                    comp_tokens = usage_stats["completion"]
                    if comp_tokens <= 0 and text_chars > 0:
                        comp_tokens = max(1, text_chars // 4)
                    try:
                        on_complete(usage_stats["prompt"], comp_tokens, usage_stats["cached"])
                    except Exception:
                        pass

        return first_event, _generator()
