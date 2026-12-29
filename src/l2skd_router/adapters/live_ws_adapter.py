"""Live API WebSocket Bridge: BidiGenerateContent (v1beta) -> OpenAI Chat Completions & SSE.

Exposes Unlimited RPM/RPD Live API models (gemini-4-live, gemini-3.8-live, etc.)
as standard HTTP/SSE OpenAI-compatible chat completions by requesting AUDIO +
output_audio_transcription, discarding binary PCM, and streaming transcript deltas.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from ..config import ModelSpec
from .base import UpstreamCompletion, UpstreamError


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text", "")))
        return "\n".join(parts)
    return str(content or "")


def convert_messages_for_live(
    messages: List[Dict[str, Any]],
    *,
    use_history_config: bool,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Converts OpenAI messages into (system_instruction, gemini_turns)."""
    system_parts: List[str] = []
    convo: List[Tuple[str, str]] = []
    for msg in messages:
        role = msg.get("role", "user")
        text = _extract_text(msg.get("content", "")).strip()
        if not text:
            continue
        if role in ("system", "developer"):
            system_parts.append(text)
        elif role == "assistant":
            convo.append(("model", text))
        else:
            convo.append(("user", text))

    # Guide model to reply clearly without audio filler when bridged to text chat
    system_parts.append(
        "Respond clearly, accurately, and concisely in plain text suitable for reading. "
        "Avoid mentioning audio or speaking aloud."
    )
    system_instruction = "\n\n".join(system_parts)

    if not convo:
        return system_instruction, [{"role": "user", "parts": [{"text": "Hello"}]}]

    if use_history_config and len(convo) > 1:
        turns = [{"role": r, "parts": [{"text": t}]} for r, t in convo]
        return system_instruction, turns

    if len(convo) == 1:
        return system_instruction, [{"role": "user", "parts": [{"text": convo[0][1]}]}]

    # Collapse history cleanly into a single user turn for models without history_config
    lines = ["Conversation history:"]
    for role, text in convo[:-1]:
        label = "User" if role == "user" else "Assistant"
        lines.append(f"{label}: {text}")
    lines.append(f"\nCurrent User Message:\n{convo[-1][1]}")
    return system_instruction, [{"role": "user", "parts": [{"text": "\n".join(lines)}]}]


def build_live_config(
    model_spec: ModelSpec,
    system_instruction: str,
    *,
    has_history: bool,
    reasoning_effort: Optional[str] = None,
) -> types.LiveConnectConfig:
    """Builds a v1beta BidiGenerateContent LiveConnectConfig safely per model."""
    kwargs: Dict[str, Any] = {
        "response_modalities": [types.Modality.AUDIO],
        "output_audio_transcription": types.AudioTranscriptionConfig(),
        "system_instruction": system_instruction,
    }

    if model_spec.live_supports_thinking:
        level = model_spec.live_default_thinking_level or "MEDIUM"
        if reasoning_effort:
            mapped = {
                "low": "LOW",
                "medium": "MEDIUM",
                "high": "HIGH",
                "minimal": "MINIMAL",
            }.get(reasoning_effort.lower())
            if mapped:
                level = mapped
        # CRITICAL: BidiGenerateContent requires UPPERCASE thinking_level!
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level.upper())

    if has_history and model_spec.live_supports_history_config:
        kwargs["history_config"] = types.HistoryConfig(
            initial_history_in_client_content=True
        )

    return types.LiveConnectConfig(**kwargs)


def _format_sse_chunk(
    *,
    chunk_id: str,
    created: int,
    model: str,
    content: Optional[str] = None,
    role: Optional[str] = None,
    finish_reason: Optional[str] = None,
) -> str:
    delta: Dict[str, Any] = {}
    if role:
        delta["role"] = role
    if content is not None:
        delta["content"] = content
    obj = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def _classify_ws_error(exc: Exception) -> UpstreamError:
    text = str(exc)
    lower = text.lower()
    if "429" in text or "resource_exhausted" in lower or "quota" in lower:
        return UpstreamError(text, status_code=429, retryable=True, raw_body=text, error_type="rate_limit_error")
    if "1007" in text or "invalid_argument" in lower or "not supported" in lower:
        return UpstreamError(text, status_code=400, retryable=True, raw_body=text)
    if "401" in text or "403" in text or "api key" in lower:
        return UpstreamError(text, status_code=401, retryable=True, raw_body=text, error_type="authentication_error")
    return UpstreamError(f"Live API WS error: {text}", status_code=502, retryable=True, raw_body=text)


class LiveWsAdapter:
    """Bridges OpenAI chat completions to Gemini BidiGenerateContent WebSocket API."""

    def __init__(
        self,
        timeout_seconds: float = 90.0,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self._client_factory = client_factory or (
            lambda api_key: genai.Client(
                api_key=api_key, http_options={"api_version": "v1beta"}
            )
        )

    async def collect_text_deltas(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
    ) -> AsyncIterator[str]:
        """Connects to BidiGenerateContent and yields incremental output transcript text."""
        messages = request_body.get("messages", [])
        use_hist = model_spec.live_supports_history_config and len(messages) > 1
        system_instruction, turns = convert_messages_for_live(
            messages, use_history_config=use_hist
        )
        config = build_live_config(
            model_spec,
            system_instruction,
            has_history=use_hist and len(turns) > 1,
            reasoning_effort=request_body.get("reasoning_effort"),
        )
        client = self._client_factory(api_key)
        thinking_enabled = model_spec.live_supports_thinking

        try:
            async with client.aio.live.connect(model=model_spec.id, config=config) as session:
                await session.send_client_content(turns=turns, turn_complete=True)

                deadline = time.monotonic() + self.timeout_seconds
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise UpstreamError(
                            f"Live WS timed out after {self.timeout_seconds}s",
                            status_code=504,
                            retryable=True,
                        )
                    emitted_any = False
                    async for response in session.receive():
                        sc = getattr(response, "server_content", None)
                        if not sc:
                            continue
                        ot = getattr(sc, "output_transcription", None)
                        if ot is not None:
                            txt = getattr(ot, "text", None)
                            if txt:
                                emitted_any = True
                                yield txt

                        interaction_status = getattr(sc, "interaction_status", None)
                        turn_complete = bool(getattr(sc, "turn_complete", False))
                        gen_complete = bool(getattr(sc, "generation_complete", False))

                        if thinking_enabled and interaction_status is not None:
                            if str(interaction_status).upper() == "IDLE":
                                return
                        elif turn_complete or gen_complete:
                            if not thinking_enabled or interaction_status is None:
                                return
                    if not emitted_any:
                        # receive() returned with nothing left
                        return
        except UpstreamError:
            raise
        except asyncio.TimeoutError as exc:
            raise UpstreamError(
                f"Live WS timed out after {self.timeout_seconds}s",
                status_code=504,
                retryable=True,
                raw_body=str(exc),
            ) from exc
        except Exception as exc:
            raise _classify_ws_error(exc) from exc

    async def create_completion(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
    ) -> UpstreamCompletion:
        chunks: List[str] = []
        delta_gen = self.collect_text_deltas(
            api_key=api_key,
            model_spec=model_spec,
            request_body=request_body,
        )
        try:
            async for delta in delta_gen:
                chunks.append(delta)
        except UpstreamError:
            if not chunks:
                raise
        full_text = "".join(chunks).strip()
        if not full_text:
            raise UpstreamError(
                f"Live API ({model_spec.id}) returned empty transcription",
                status_code=502,
                retryable=True,
            )

        est_out = max(1, len(full_text) // 4)
        est_in = max(1, sum(len(str(m.get("content", ""))) for m in request_body.get("messages", [])) // 4)
        payload = {
            "id": f"chatcmpl-live-{uuid.uuid4().hex[:20]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": exposed_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": full_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": est_in,
                "completion_tokens": est_out,
                "total_tokens": est_in + est_out,
            },
        }
        return UpstreamCompletion(
            payload=payload,
            prompt_tokens=est_in,
            completion_tokens=est_out,
            total_tokens=est_in + est_out,
            raw_model=model_spec.id,
        )

    async def open_stream(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
        on_complete: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[str, AsyncIterator[str]]:
        """Primes the Live WS stream and yields OpenAI SSE chunks."""
        chunk_id = f"chatcmpl-live-{uuid.uuid4().hex[:20]}"
        created = int(time.time())
        include_usage = bool((request_body.get("stream_options") or {}).get("include_usage"))
        est_in = max(
            1,
            sum(len(str(m.get("content", ""))) for m in request_body.get("messages", [])) // 4,
        )
        delta_gen = self.collect_text_deltas(
            api_key=api_key,
            model_spec=model_spec,
            request_body=request_body,
        )

        # Prime: await the first non-empty text chunk so failover happens cleanly before 200 OK
        try:
            first_delta = await asyncio.wait_for(
                delta_gen.__anext__(), timeout=min(self.timeout_seconds, 30.0)
            )
        except StopAsyncIteration as exc:
            raise UpstreamError(
                f"Live API ({model_spec.id}) closed without producing text",
                status_code=502,
                retryable=True,
            ) from exc
        except asyncio.TimeoutError as exc:
            raise UpstreamError(
                f"Live API ({model_spec.id}) timed out before first token",
                status_code=504,
                retryable=True,
            ) from exc

        async def _sse_gen() -> AsyncIterator[str]:
            total_chars = len(first_delta)
            try:
                yield _format_sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=exposed_model,
                    role="assistant",
                    content=first_delta,
                )
                async for delta in delta_gen:
                    total_chars += len(delta)
                    yield _format_sse_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=exposed_model,
                        content=delta,
                    )
                yield _format_sse_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=exposed_model,
                    finish_reason="stop",
                )
                if include_usage:
                    est_out = max(1, total_chars // 4)
                    usage_chunk = {
                        "id": chunk_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": exposed_model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": est_in,
                            "completion_tokens": est_out,
                            "total_tokens": est_in + est_out,
                        },
                    }
                    yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if on_complete is not None:
                    try:
                        on_complete(est_in, max(1, total_chars // 4))
                    except Exception:
                        pass

        return first_delta, _sse_gen()
