"""Live API WebSocket Bridge: BidiGenerateContent (v1beta) -> OpenAI Chat Completions & SSE.

Exposes Unlimited RPM/RPD Live API models (gemini-4-live, gemini-3.8-live, etc.)
as standard HTTP/SSE OpenAI-compatible chat completions with:
- Stateful warm WebSocket session pooling (reuses open WS, sends only delta turn)
- Server-side Session Resumption (2h handles surviving ~10m WS lifetime & GoAway)
- Context Window Compression (sliding window for unbounded sessions & TPM relief)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass, field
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


def _estimate_pairs_tokens(pairs: List[Tuple[str, str]]) -> int:
    chars = sum(len(t) + 8 for _, t in pairs)
    return max(0, math.ceil(chars / 3.5)) if chars else 0


def extract_live_conversation(
    messages: List[Dict[str, Any]],
) -> Tuple[str, List[Tuple[str, str]]]:
    """Extracts (system_instruction, [(role, text), ...]) without collapsing turns."""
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
        convo = [("user", "Hello")]
    return system_instruction, convo


def convert_messages_for_live(
    messages: List[Dict[str, Any]],
    *,
    use_history_config: bool,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Converts OpenAI messages into (system_instruction, gemini_turns)."""
    system_instruction, convo = extract_live_conversation(messages)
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
    resumption_handle: Optional[str] = None,
    enable_session_resumption: bool = True,
    enable_compression: bool = True,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
) -> types.LiveConnectConfig:
    """Builds a v1beta BidiGenerateContent LiveConnectConfig safely per model."""
    kwargs: Dict[str, Any] = {
        "response_modalities": [types.Modality.AUDIO],
        "output_audio_transcription": types.AudioTranscriptionConfig(),
        "system_instruction": system_instruction,
    }
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    if top_p is not None:
        kwargs["top_p"] = float(top_p)
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = int(max_output_tokens)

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

    if enable_session_resumption and model_spec.live_supports_session_resumption:
        kwargs["session_resumption"] = types.SessionResumptionConfig(
            handle=resumption_handle
        )

    if enable_compression and model_spec.live_supports_session_resumption:
        kwargs["context_window_compression"] = types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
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
        return UpstreamError(
            text, status_code=429, retryable=True, raw_body=text, error_type="rate_limit_error"
        )
    if "1007" in text or "invalid_argument" in lower or "not supported" in lower:
        return UpstreamError(text, status_code=400, retryable=True, raw_body=text)
    if "401" in text or "403" in text or "api key" in lower:
        return UpstreamError(
            text, status_code=401, retryable=True, raw_body=text, error_type="authentication_error"
        )
    return UpstreamError(f"Live API WS error: {text}", status_code=502, retryable=True, raw_body=text)


def _is_unsupported_config_error(exc: Exception) -> bool:
    lower = str(exc).lower()
    return any(
        tok in lower
        for tok in (
            "1007",
            "invalid_argument",
            "unknown name",
            "not supported",
            "session_resumption",
            "sessionresumption",
            "context_window_compression",
            "contextwindowcompression",
        )
    )


def _match_delta(
    sent_turns: List[Tuple[str, str]],
    convo_pairs: List[Tuple[str, str]],
) -> Optional[Tuple[List[Dict[str, Any]], int]]:
    """Checks if convo_pairs strictly extends sent_turns by new user delta turn(s)."""
    if not sent_turns or len(convo_pairs) <= len(sent_turns):
        return None
    if convo_pairs[-1][0] != "user":
        return None

    prefix = convo_pairs[: len(sent_turns)]
    exact_match = prefix == sent_turns
    if not exact_match:
        # Allow minor spacing/punctuation drift on assistant transcripts as long as all user turns match
        if len(convo_pairs) != len(sent_turns) + 1:
            return None
        sent_users = [t for r, t in sent_turns if r == "user"]
        prefix_users = [t for r, t in prefix if r == "user"]
        sent_roles = [r for r, _ in sent_turns]
        prefix_roles = [r for r, _ in prefix]
        if sent_roles != prefix_roles or sent_users != prefix_users:
            return None

    delta_pairs = convo_pairs[len(sent_turns) :]
    delta_turns = [{"role": r, "parts": [{"text": t}]} for r, t in delta_pairs]
    return delta_turns, _estimate_pairs_tokens(sent_turns)


def _make_session_key(
    api_key: str,
    model_id: str,
    system_instruction: str,
    first_user_text: str,
    reasoning_effort: Optional[str],
) -> str:
    key_fp = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:12]
    material = json.dumps(
        [key_fp, model_id, system_instruction, first_user_text[:2048], (reasoning_effort or "").lower()],
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


@dataclass
class PooledLiveSession:
    session_key: str
    model_id: str
    cm: Any = None
    ws: Any = None
    sent_turns: List[Tuple[str, str]] = field(default_factory=list)
    resumption_handle: Optional[str] = None
    resumption_updated_ts: float = 0.0
    created_ts: float = 0.0
    last_used_ts: float = 0.0
    go_away_received: bool = False
    supports_extensions: bool = True
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class LiveWsAdapter:
    """Bridges OpenAI chat completions to Gemini BidiGenerateContent WebSocket API with session pooling."""

    def __init__(
        self,
        timeout_seconds: float = 90.0,
        client_factory: Optional[Callable[[str], Any]] = None,
        idle_ttl_seconds: float = 120.0,
        resumption_ttl_seconds: float = 5400.0,
        max_sessions: int = 8,
        enable_pool: bool = True,
        db: Optional[Any] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.idle_ttl_seconds = idle_ttl_seconds
        self.resumption_ttl_seconds = resumption_ttl_seconds
        self.max_sessions = max(1, int(max_sessions))
        self.enable_pool = enable_pool
        self._db = db
        self._client_factory = client_factory or (
            lambda api_key: genai.Client(
                api_key=api_key, http_options={"api_version": "v1beta"}
            )
        )
        self._pool: Dict[str, PooledLiveSession] = {}
        self._pool_lock = asyncio.Lock()
        self._ws_warm_hits = 0
        self._ws_resumed_hits = 0
        self._ws_fresh_connects = 0

    def pool_stats(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        ts = now_ts if now_ts is not None else time.time()
        warm = 0
        handles = 0
        for entry in list(self._pool.values()):
            if entry.ws is not None and not entry.go_away_received and (ts - entry.last_used_ts) < self.idle_ttl_seconds:
                warm += 1
            if entry.resumption_handle and (ts - entry.resumption_updated_ts) < self.resumption_ttl_seconds:
                handles += 1
        if self._db is not None:
            try:
                handles = max(
                    handles,
                    int(self._db.count_live_sessions(self.resumption_ttl_seconds, now_ts=ts)),
                )
            except Exception:
                pass
        return {
            "warm_ws_sessions": warm,
            "resumption_handles": handles,
            "ws_warm_hits": self._ws_warm_hits,
            "ws_resumed_hits": self._ws_resumed_hits,
            "ws_fresh_connects": self._ws_fresh_connects,
        }

    @staticmethod
    async def _close_entry_ws(entry: PooledLiveSession) -> None:
        cm, ws = entry.cm, entry.ws
        entry.cm = None
        entry.ws = None
        entry.go_away_received = False
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass
        elif ws is not None:
            close_fn = getattr(ws, "close", None)
            if callable(close_fn):
                try:
                    await close_fn()
                except Exception:
                    pass

    async def aclose(self) -> None:
        async with self._pool_lock:
            entries = list(self._pool.values())
            self._pool.clear()
        for entry in entries:
            await self._close_entry_ws(entry)

    async def clear_pool(self) -> int:
        async with self._pool_lock:
            entries = list(self._pool.values())
            self._pool.clear()
        for entry in entries:
            await self._close_entry_ws(entry)
        db_cleared = 0
        if self._db is not None:
            try:
                db_cleared = int(self._db.clear_live_sessions())
            except Exception:
                pass
        return max(len(entries), db_cleared)

    async def _evict_if_needed(self, keep_key: Optional[str] = None) -> None:
        ts = time.time()
        # Close expired warm sockets (keep resumption handles if still valid)
        to_close: List[PooledLiveSession] = []
        to_drop: List[str] = []
        open_entries: List[PooledLiveSession] = []
        for k, entry in list(self._pool.items()):
            if entry.lock.locked():
                continue
            if entry.ws is not None and (
                entry.go_away_received
                or (ts - entry.last_used_ts) >= self.idle_ttl_seconds
                or (ts - entry.created_ts) >= 540.0
            ):
                to_close.append(entry)
            elif entry.ws is not None:
                open_entries.append(entry)
            handle_expired = (
                not entry.resumption_handle
                or (ts - entry.resumption_updated_ts) >= self.resumption_ttl_seconds
            )
            if entry.ws is None and handle_expired and k != keep_key:
                to_drop.append(k)

        for k in to_drop:
            self._pool.pop(k, None)

        if len(open_entries) > self.max_sessions:
            open_entries.sort(key=lambda e: e.last_used_ts)
            for entry in open_entries[: len(open_entries) - self.max_sessions]:
                if entry.session_key != keep_key:
                    to_close.append(entry)

        for entry in to_close:
            await self._close_entry_ws(entry)

    async def _get_or_create_entry(self, session_key: str, model_id: str) -> PooledLiveSession:
        async with self._pool_lock:
            await self._evict_if_needed(keep_key=session_key)
            entry = self._pool.get(session_key)
            if entry is None:
                entry = PooledLiveSession(session_key=session_key, model_id=model_id)
                if self._db is not None:
                    try:
                        saved = self._db.get_live_session(
                            session_key, max_age_seconds=self.resumption_ttl_seconds
                        )
                        if saved and saved.get("model_id") == model_id:
                            entry.resumption_handle = saved["resumption_handle"]
                            entry.resumption_updated_ts = float(saved["updated_at"])
                            entry.sent_turns = list(saved["sent_turns"])
                    except Exception:
                        pass
                self._pool[session_key] = entry
            return entry

    async def _open_ws_with_fallback(
        self,
        *,
        client: Any,
        model_spec: ModelSpec,
        system_instruction: str,
        has_history: bool,
        reasoning_effort: Optional[str],
        resumption_handle: Optional[str],
        enable_extensions: bool,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> Tuple[Any, Any, bool]:
        """Opens a BidiGenerateContent WS, falling back if extensions aren't accepted."""
        try:
            config = build_live_config(
                model_spec,
                system_instruction,
                has_history=has_history,
                reasoning_effort=reasoning_effort,
                resumption_handle=resumption_handle,
                enable_session_resumption=enable_extensions,
                enable_compression=enable_extensions,
                temperature=temperature,
                top_p=top_p,
                max_output_tokens=max_output_tokens,
            )
            cm = client.aio.live.connect(model=model_spec.id, config=config)
            ws = await cm.__aenter__()
            return cm, ws, enable_extensions
        except Exception as exc:
            if enable_extensions and resumption_handle is None and _is_unsupported_config_error(exc):
                config = build_live_config(
                    model_spec,
                    system_instruction,
                    has_history=has_history,
                    reasoning_effort=reasoning_effort,
                    resumption_handle=None,
                    enable_session_resumption=False,
                    enable_compression=False,
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_output_tokens,
                )
                cm = client.aio.live.connect(model=model_spec.id, config=config)
                ws = await cm.__aenter__()
                return cm, ws, False
            raise

    async def _run_turn(
        self,
        *,
        ws: Any,
        turns: List[Dict[str, Any]],
        thinking_enabled: bool,
        entry: PooledLiveSession,
    ) -> AsyncIterator[str]:
        await ws.send_client_content(turns=turns, turn_complete=True)
        deadline = time.monotonic() + self.timeout_seconds
        empty_iters = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise UpstreamError(
                    f"Live WS timed out after {self.timeout_seconds}s",
                    status_code=504,
                    retryable=True,
                )
            emitted_any = False
            async for response in ws.receive():
                # Capture server session resumption updates
                res_upd = getattr(response, "session_resumption_update", None)
                if res_upd is not None:
                    resumable = bool(getattr(res_upd, "resumable", False))
                    new_handle = getattr(res_upd, "new_handle", None)
                    if resumable and new_handle:
                        entry.resumption_handle = str(new_handle)
                        entry.resumption_updated_ts = time.time()

                # Capture GoAway signal so WS is closed cleanly after this turn finishes
                if getattr(response, "go_away", None) is not None:
                    entry.go_away_received = True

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
                    status_val = str(getattr(interaction_status, "value", interaction_status)).upper()
                    if (status_val == "IDLE" or status_val.endswith(".IDLE")) and emitted_any:
                        return
                elif (turn_complete or gen_complete) and emitted_any:
                    if not thinking_enabled or interaction_status is None:
                        return
            if not emitted_any:
                # Stale end-of-turn frame may have closed receive() before new turn began.
                empty_iters += 1
                if empty_iters > 2 or (deadline - time.monotonic()) <= 0:
                    return
                continue

    async def _start_turn(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        meta_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, int, AsyncIterator[str]]:
        """Acquires warm WS, resumed WS, or fresh WS and primes the first transcript delta."""
        messages = request_body.get("messages", [])
        system_instruction, convo_pairs = extract_live_conversation(messages)
        first_user = next((t for r, t in convo_pairs if r == "user"), "")
        reasoning_effort = request_body.get("reasoning_effort")
        temperature = request_body.get("temperature")
        top_p = request_body.get("top_p")
        max_output_tokens = request_body.get("max_completion_tokens") or request_body.get("max_tokens")
        client = self._client_factory(api_key)
        thinking_enabled = model_spec.live_supports_thinking

        session_key = _make_session_key(
            api_key, model_spec.id, system_instruction, first_user, reasoning_effort
        )
        entry = await self._get_or_create_entry(session_key, model_spec.id)

        _, full_turns = convert_messages_for_live(messages, use_history_config=False)

        # Build attempt order: warm -> resumed -> fresh
        ts = time.time()
        delta_match = _match_delta(entry.sent_turns, convo_pairs) if self.enable_pool else None

        can_warm = (
            self.enable_pool
            and delta_match is not None
            and entry.ws is not None
            and not entry.go_away_received
            and (ts - entry.last_used_ts) < self.idle_ttl_seconds
            and (ts - entry.created_ts) < 540.0
            and not entry.lock.locked()
        )
        can_resume = (
            self.enable_pool
            and delta_match is not None
            and bool(entry.resumption_handle)
            and (ts - entry.resumption_updated_ts) < self.resumption_ttl_seconds
            and model_spec.live_supports_session_resumption
        )

        # If lock is busy (rare concurrent call on same session), skip pool and open standalone fresh WS
        if entry.lock.locked():
            entry = PooledLiveSession(session_key=f"{session_key}-dup", model_id=model_spec.id)
            can_warm = False
            can_resume = False

        await entry.lock.acquire()
        live_mode = "ws_fresh"
        saved_prefix_tokens = 0
        first_delta: Optional[str] = None
        turn_gen: Optional[AsyncIterator[str]] = None
        used_ws = False

        try:
            # 1) Try warm open WS reuse
            if can_warm and delta_match is not None:
                delta_turns, saved_tok = delta_match
                try:
                    gen = self._run_turn(
                        ws=entry.ws,
                        turns=delta_turns,
                        thinking_enabled=thinking_enabled,
                        entry=entry,
                    )
                    first_delta = await asyncio.wait_for(
                        gen.__anext__(), timeout=min(self.timeout_seconds, 12.0)
                    )
                    turn_gen = gen
                    live_mode = "ws_warm"
                    saved_prefix_tokens = saved_tok
                    self._ws_warm_hits += 1
                    used_ws = True
                except Exception:
                    await self._close_entry_ws(entry)

            # 2) Try session resumption with saved handle
            if first_delta is None and can_resume and delta_match is not None and entry.resumption_handle:
                delta_turns, saved_tok = delta_match
                handle = entry.resumption_handle
                await self._close_entry_ws(entry)
                try:
                    cm, ws, ext_ok = await self._open_ws_with_fallback(
                        client=client,
                        model_spec=model_spec,
                        system_instruction=system_instruction,
                        has_history=False,
                        reasoning_effort=reasoning_effort,
                        resumption_handle=handle,
                        enable_extensions=True,
                        temperature=temperature,
                        top_p=top_p,
                        max_output_tokens=max_output_tokens,
                    )
                    entry.cm = cm
                    entry.ws = ws
                    entry.created_ts = time.time()
                    entry.go_away_received = False
                    entry.supports_extensions = ext_ok
                    gen = self._run_turn(
                        ws=ws,
                        turns=delta_turns,
                        thinking_enabled=thinking_enabled,
                        entry=entry,
                    )
                    first_delta = await asyncio.wait_for(
                        gen.__anext__(), timeout=min(self.timeout_seconds, 12.0)
                    )
                    turn_gen = gen
                    live_mode = "ws_resumed"
                    saved_prefix_tokens = saved_tok
                    self._ws_resumed_hits += 1
                    used_ws = True
                except Exception:
                    entry.resumption_handle = None
                    entry.resumption_updated_ts = 0.0
                    if self._db is not None and not entry.session_key.endswith("-dup"):
                        try:
                            self._db.delete_live_session(entry.session_key)
                        except Exception:
                            pass
                    await self._close_entry_ws(entry)

            # 3) Fresh WS connect with full history
            if first_delta is None:
                await self._close_entry_ws(entry)
                cm, ws, ext_ok = await self._open_ws_with_fallback(
                    client=client,
                    model_spec=model_spec,
                    system_instruction=system_instruction,
                    has_history=False,
                    reasoning_effort=reasoning_effort,
                    resumption_handle=None,
                    enable_extensions=self.enable_pool and entry.supports_extensions,
                    temperature=temperature,
                    top_p=top_p,
                    max_output_tokens=max_output_tokens,
                )
                entry.cm = cm
                entry.ws = ws
                entry.created_ts = time.time()
                entry.go_away_received = False
                entry.supports_extensions = ext_ok
                entry.sent_turns = []
                gen = self._run_turn(
                    ws=ws,
                    turns=full_turns,
                    thinking_enabled=thinking_enabled,
                    entry=entry,
                )
                try:
                    first_delta = await asyncio.wait_for(
                        gen.__anext__(), timeout=min(self.timeout_seconds, 12.0)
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
                turn_gen = gen
                live_mode = "ws_fresh"
                saved_prefix_tokens = 0
                self._ws_fresh_connects += 1
                used_ws = True
        except UpstreamError:
            await self._close_entry_ws(entry)
            entry.lock.release()
            raise
        except Exception as exc:
            await self._close_entry_ws(entry)
            entry.lock.release()
            raise _classify_ws_error(exc) from exc

        if meta_out is not None:
            meta_out["live_mode"] = live_mode
            meta_out["cached_tokens"] = saved_prefix_tokens

        assert first_delta is not None and turn_gen is not None and used_ws

        async def _tail_gen() -> AsyncIterator[str]:
            collected = [first_delta]
            completed_cleanly = False
            try:
                async for d in turn_gen:
                    collected.append(d)
                    yield d
                completed_cleanly = True
            finally:
                try:
                    if completed_cleanly:
                        full_reply = "".join(collected).strip()
                        if full_reply:
                            entry.sent_turns = convo_pairs + [("model", full_reply)]
                        else:
                            entry.sent_turns = list(convo_pairs)
                        entry.last_used_ts = time.time()
                        if (
                            self._db is not None
                            and entry.resumption_handle
                            and not entry.session_key.endswith("-dup")
                        ):
                            try:
                                self._db.save_live_session(
                                    entry.session_key,
                                    entry.model_id,
                                    entry.resumption_handle,
                                    entry.sent_turns,
                                    updated_at=entry.resumption_updated_ts or entry.last_used_ts,
                                )
                            except Exception:
                                pass
                        if not self.enable_pool or entry.go_away_received or entry.session_key.endswith("-dup"):
                            await self._close_entry_ws(entry)
                    else:
                        await self._close_entry_ws(entry)
                finally:
                    if entry.lock.locked():
                        entry.lock.release()
                if self.enable_pool:
                    async with self._pool_lock:
                        await self._evict_if_needed(keep_key=entry.session_key)

        return live_mode, first_delta, saved_prefix_tokens, _tail_gen()

    async def collect_text_deltas(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
    ) -> AsyncIterator[str]:
        """Connects (or reuses pool) and yields incremental output transcript text."""
        _, first_delta, _, tail_gen = await self._start_turn(
            api_key=api_key,
            model_spec=model_spec,
            request_body=request_body,
        )
        yield first_delta
        async for delta in tail_gen:
            yield delta

    async def create_completion(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
    ) -> UpstreamCompletion:
        meta: Dict[str, Any] = {}
        live_mode, first_delta, saved_prefix_tokens, tail_gen = await self._start_turn(
            api_key=api_key,
            model_spec=model_spec,
            request_body=request_body,
            meta_out=meta,
        )
        chunks = [first_delta]
        try:
            async for delta in tail_gen:
                chunks.append(delta)
        except UpstreamError:
            if not chunks:
                raise
        full_text = "".join(chunks).strip()
        stop_arg = request_body.get("stop")
        if stop_arg:
            stops = [stop_arg] if isinstance(stop_arg, str) else [str(s) for s in stop_arg if s]
            for s in stops:
                idx = full_text.find(s)
                if idx != -1:
                    full_text = full_text[:idx]
        if not full_text:
            raise UpstreamError(
                f"Live API ({model_spec.id}) returned empty transcription",
                status_code=502,
                retryable=True,
            )

        est_out = max(1, len(full_text) // 4)
        est_in = max(
            1,
            sum(len(str(m.get("content", ""))) for m in request_body.get("messages", [])) // 4,
        )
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
                "prompt_tokens_details": {"cached_tokens": saved_prefix_tokens},
            },
        }
        return UpstreamCompletion(
            payload=payload,
            prompt_tokens=est_in,
            completion_tokens=est_out,
            total_tokens=est_in + est_out,
            cached_tokens=saved_prefix_tokens,
            raw_model=model_spec.id,
            extra={"live_mode": live_mode},
        )

    async def open_stream(
        self,
        *,
        api_key: str,
        model_spec: ModelSpec,
        request_body: Dict[str, Any],
        exposed_model: str,
        on_complete: Optional[Callable[..., None]] = None,
        meta_out: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, AsyncIterator[str]]:
        """Primes the Live WS stream (warm/resumed/fresh) and yields OpenAI SSE chunks."""
        chunk_id = f"chatcmpl-live-{uuid.uuid4().hex[:20]}"
        created = int(time.time())
        include_usage = bool((request_body.get("stream_options") or {}).get("include_usage"))
        est_in = max(
            1,
            sum(len(str(m.get("content", ""))) for m in request_body.get("messages", [])) // 4,
        )
        live_mode, first_delta, saved_prefix_tokens, tail_gen = await self._start_turn(
            api_key=api_key,
            model_spec=model_spec,
            request_body=request_body,
            meta_out=meta_out,
        )
        if meta_out is not None:
            meta_out["live_mode"] = live_mode
            meta_out["cached_tokens"] = saved_prefix_tokens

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
                async for delta in tail_gen:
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
                            "prompt_tokens_details": {"cached_tokens": saved_prefix_tokens},
                        },
                    }
                    yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if on_complete is not None:
                    try:
                        on_complete(est_in, max(1, total_chars // 4), saved_prefix_tokens)
                    except Exception:
                        pass

        return first_delta, _sse_gen()
