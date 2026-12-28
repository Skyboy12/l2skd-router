"""Core Router orchestration: Smart classification, multi-key/model failover, and logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from .adapters.audio_adapter import AudioAdapter
from .adapters.base import UpstreamCompletion, UpstreamError
from .adapters.embeddings_adapter import EmbeddingsAdapter
from .adapters.live_ws_adapter import LiveWsAdapter
from .adapters.rest_adapter import RestAdapter
from .classifier import ClassificationResult, SmartClassifier
from .config import MODEL_ALIASES, MODEL_CATALOG, TIER_POOLS, ModelSpec, Settings
from .db import RouterDB
from .quota import QuotaScheduler, estimate_tokens, inspect_request_requirements


@dataclass
class RouteResponse:
    headers: Dict[str, str]
    completion: Optional[UpstreamCompletion] = None
    stream: Optional[AsyncIterator[str]] = None
    status_code: int = 200


class GeminiRouter:
    def __init__(
        self,
        settings: Settings,
        db: RouterDB,
        *,
        rest_adapter: Optional[RestAdapter] = None,
        live_adapter: Optional[LiveWsAdapter] = None,
        embeddings_adapter: Optional[EmbeddingsAdapter] = None,
        audio_adapter: Optional[AudioAdapter] = None,
        classifier: Optional[SmartClassifier] = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.scheduler = QuotaScheduler(db)
        self.rest_adapter = rest_adapter or RestAdapter(timeout_seconds=settings.rest_timeout_seconds)
        self.live_adapter = live_adapter or LiveWsAdapter(timeout_seconds=settings.live_ws_timeout_seconds)
        self.embeddings_adapter = embeddings_adapter or EmbeddingsAdapter()
        self.audio_adapter = audio_adapter or AudioAdapter()
        self.classifier = classifier or SmartClassifier(
            self.scheduler, timeout_seconds=settings.decision_timeout_seconds
        )

    async def aclose(self) -> None:
        await self.rest_adapter.aclose()
        await self.embeddings_adapter.aclose()

    def is_decision_classifier_enabled(self) -> bool:
        val = self.db.get_setting("enable_decision_classifier")
        if val is None:
            return self.settings.enable_decision_classifier
        return val.lower() in ("1", "true", "yes", "on")

    def is_live_fallback_enabled(self) -> bool:
        val = self.db.get_setting("enable_live_fallback")
        if val is None:
            return self.settings.enable_live_fallback
        return val.lower() in ("1", "true", "yes", "on")

    async def _resolve_chat_plan(
        self,
        requested_model: str,
        messages: List[Dict[str, Any]],
        *,
        est_tokens: int,
        require_tools: bool,
        require_json: bool,
        require_vision: bool,
    ) -> Tuple[List[ModelSpec], ClassificationResult]:
        req = requested_model.strip() or "auto"
        has_structured_or_media = require_tools or require_json or require_vision
        allow_live = self.is_live_fallback_enabled() and not has_structured_or_media

        if req == "auto":
            cls = await self.classifier.classify(
                messages,
                est_tokens=est_tokens,
                require_tools=require_tools,
                require_json=require_json,
                require_vision=require_vision,
                enable_decision_api=self.is_decision_classifier_enabled(),
            )
            if cls.tier == "smart":
                chain = ["smart", "balanced", "unlimited-live", "fast"]
            elif cls.tier == "balanced":
                chain = ["balanced", "smart", "unlimited-live", "fast"]
            elif cls.tier == "unlimited-live":
                chain = ["unlimited-live", "fast", "balanced", "smart"]
            else:
                chain = ["unlimited-live", "fast", "balanced", "smart"]
            return self.scheduler.build_model_list(chain, allow_live=allow_live), cls

        if req == "live-thinking":
            cls = ClassificationResult(tier="unlimited-live", source="explicit")
            if has_structured_or_media:
                return self.scheduler.build_model_list(["balanced", "smart"], allow_live=False), cls
            return (
                self.scheduler.build_model_list(
                    ["gemini-3.8-live-extended-thinking", "gemini-4-live", "gemini-3.8-live"],
                    allow_live=True,
                ),
                cls,
            )

        if req in ("unlimited-live", "live"):
            cls = ClassificationResult(tier="unlimited-live", source="explicit")
            if has_structured_or_media:
                return self.scheduler.build_model_list(["balanced", "smart"], allow_live=False), cls
            return self.scheduler.build_model_list(["unlimited-live"], allow_live=True), cls

        if req in MODEL_ALIASES:
            chain = MODEL_ALIASES[req]
            cls = ClassificationResult(tier=chain[0], source="explicit")
            return self.scheduler.build_model_list(chain, allow_live=allow_live), cls

        if req in MODEL_CATALOG:
            spec = MODEL_CATALOG[req]
            cls = ClassificationResult(tier=spec.tier, source="explicit")
            # Explicit model tries itself strictly (across all API keys)
            return [spec], cls

        # Unknown model name: try passthrough via REST adapter using first key if any
        raise UpstreamError(
            f"Model '{req}' is not configured in L2SKD Router. Call GET /v1/models for available models.",
            status_code=404,
            retryable=False,
            error_type="invalid_request_error",
        )

    @staticmethod
    def _build_headers(
        requested_model: str,
        selected_model: str,
        tier: str,
        transport: str,
        classifier_source: str,
        attempts: int,
    ) -> Dict[str, str]:
        return {
            "X-Router-Requested-Model": requested_model,
            "X-Router-Selected-Model": selected_model,
            "X-Router-Tier": tier,
            "X-Router-Transport": transport,
            "X-Router-Classifier": classifier_source,
            "X-Router-Attempts": str(attempts),
        }

    async def route_chat_completion(
        self,
        request_body: Dict[str, Any],
    ) -> RouteResponse:
        start = time.perf_counter()
        requested_model = str(request_body.get("model") or "auto")
        messages = request_body.get("messages") or []
        stream = bool(request_body.get("stream", False))
        est_tokens = estimate_tokens(messages, request_body.get("tools"))
        require_tools, require_json, require_vision = inspect_request_requirements(
            messages, request_body.get("tools"), request_body.get("response_format")
        )

        models, cls = await self._resolve_chat_plan(
            requested_model,
            messages,
            est_tokens=est_tokens,
            require_tools=require_tools,
            require_json=require_json,
            require_vision=require_vision,
        )

        candidates = self.scheduler.pick_candidates(
            models,
            est_tokens=est_tokens,
            require_tools=require_tools,
            require_json=require_json,
            require_vision=require_vision,
            enforce_capabilities=True,
        )
        # If strict capability filter removed everything (e.g. client explicitly asked for Gemma with tools),
        # retry with enforce_capabilities=False for explicit single-model requests.
        if not candidates and requested_model in MODEL_CATALOG:
            candidates = self.scheduler.pick_candidates(
                models, est_tokens=est_tokens, enforce_capabilities=False
            )

        if not candidates:
            keys_count = len(self.db.list_keys(enabled_only=True))
            msg = (
                "No enabled Gemini API keys configured in router pool."
                if keys_count == 0
                else f"All candidate slots for model '{requested_model}' are exhausted or in cooldown."
            )
            status = 503 if keys_count == 0 else 429
            self.db.log_request(
                endpoint="/v1/chat/completions",
                requested_model=requested_model,
                routed_model=None,
                tier=cls.tier,
                transport=None,
                classifier=cls.source,
                key_label=None,
                status_code=status,
                latency_ms=int((time.perf_counter() - start) * 1000),
                attempts=0,
                error=msg,
            )
            raise UpstreamError(msg, status_code=status, retryable=False, error_type="rate_limit_error")

        last_error: Optional[UpstreamError] = None
        attempts = 0
        max_attempts = min(len(candidates), 10)

        for slot in candidates[:max_attempts]:
            attempts += 1
            spec = slot.model
            key = slot.key
            adapter = self.live_adapter if spec.transport == "live-ws" else self.rest_adapter

            try:
                if stream:
                    _, sse_gen = await adapter.open_stream(
                        api_key=key.api_key,
                        model_spec=spec,
                        request_body=request_body,
                        exposed_model=requested_model,
                    )
                    self.db.record_usage(key.id, spec.id, est_tokens)
                    self.db.bump_key_stats(key.id, is_error=False)
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    self.db.log_request(
                        endpoint="/v1/chat/completions",
                        requested_model=requested_model,
                        routed_model=spec.id,
                        tier=spec.tier,
                        transport=spec.transport,
                        classifier=cls.source,
                        key_label=key.label,
                        status_code=200,
                        latency_ms=latency_ms,
                        prompt_tokens=est_tokens,
                        attempts=attempts,
                    )
                    headers = self._build_headers(
                        requested_model, spec.id, spec.tier, spec.transport, cls.source, attempts
                    )
                    return RouteResponse(headers=headers, stream=sse_gen)

                completion = await adapter.create_completion(
                    api_key=key.api_key,
                    model_spec=spec,
                    request_body=request_body,
                    exposed_model=requested_model,
                )
                total_tok = completion.total_tokens or est_tokens
                self.db.record_usage(key.id, spec.id, total_tok)
                self.db.bump_key_stats(key.id, is_error=False)
                latency_ms = int((time.perf_counter() - start) * 1000)
                self.db.log_request(
                    endpoint="/v1/chat/completions",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier=spec.tier,
                    transport=spec.transport,
                    classifier=cls.source,
                    key_label=key.label,
                    status_code=200,
                    latency_ms=latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                    attempts=attempts,
                )
                headers = self._build_headers(
                    requested_model, spec.id, spec.tier, spec.transport, cls.source, attempts
                )
                return RouteResponse(headers=headers, completion=completion)

            except UpstreamError as exc:
                last_error = exc
                self.db.bump_key_stats(key.id, is_error=True, last_error=exc.message)
                if exc.retryable:
                    self.scheduler.mark_error(key.id, spec.id, exc.status_code, exc.raw_body or exc.message)
                    continue
                self.db.log_request(
                    endpoint="/v1/chat/completions",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier=spec.tier,
                    transport=spec.transport,
                    classifier=cls.source,
                    key_label=key.label,
                    status_code=exc.status_code,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                    attempts=attempts,
                    error=exc.message,
                )
                raise

        err = last_error or UpstreamError("All upstream candidates failed", status_code=502)
        self.db.log_request(
            endpoint="/v1/chat/completions",
            requested_model=requested_model,
            routed_model=None,
            tier=cls.tier,
            transport=None,
            classifier=cls.source,
            key_label=None,
            status_code=err.status_code,
            latency_ms=int((time.perf_counter() - start) * 1000),
            attempts=attempts,
            error=err.message,
        )
        raise err

    async def route_embeddings(self, request_body: Dict[str, Any]) -> RouteResponse:
        start = time.perf_counter()
        requested_model = str(request_body.get("model") or "gemini-embedding-2")
        # Map OpenAI embedding aliases to gemini-embedding-2
        resolved = requested_model
        if resolved in MODEL_ALIASES and MODEL_ALIASES[resolved][0] in MODEL_CATALOG:
            resolved = MODEL_ALIASES[resolved][0]
        if resolved not in TIER_POOLS["embeddings"]:
            raise UpstreamError(
                f"Unsupported embedding model '{requested_model}'. Use 'gemini-embedding-2' or 'gemini-embedding-001'.",
                status_code=400,
                retryable=False,
            )

        # CRITICAL: strictly NO cross-space fallback between embedding-2 and embedding-001
        spec = MODEL_CATALOG[resolved]
        inp = request_body.get("input", "")
        est_tokens = max(1, len(str(inp)) // 4)
        candidates = self.scheduler.pick_candidates([spec], est_tokens=est_tokens, enforce_capabilities=False)
        if not candidates:
            raise UpstreamError(
                f"No available key slot for embedding model '{resolved}'.",
                status_code=429,
                retryable=False,
                error_type="rate_limit_error",
            )

        last_err: Optional[UpstreamError] = None
        for idx, slot in enumerate(candidates, start=1):
            try:
                comp = await self.embeddings_adapter.create_embeddings(
                    api_key=slot.key.api_key,
                    model_id=spec.id,
                    request_body=request_body,
                )
                self.db.record_usage(slot.key.id, spec.id, comp.total_tokens or est_tokens)
                self.db.bump_key_stats(slot.key.id, is_error=False)
                self.db.log_request(
                    endpoint="/v1/embeddings",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier="embeddings",
                    transport="embeddings",
                    classifier="explicit",
                    key_label=slot.key.label,
                    status_code=200,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                    prompt_tokens=comp.prompt_tokens,
                    attempts=idx,
                )
                headers = self._build_headers(requested_model, spec.id, "embeddings", "embeddings", "explicit", idx)
                return RouteResponse(headers=headers, completion=comp)
            except UpstreamError as exc:
                last_err = exc
                self.db.bump_key_stats(slot.key.id, is_error=True, last_error=exc.message)
                if exc.retryable:
                    self.scheduler.mark_error(slot.key.id, spec.id, exc.status_code, exc.raw_body or exc.message)
                    continue
                raise
        raise last_err or UpstreamError("Embeddings failed", status_code=502)

    async def route_transcription(
        self,
        *,
        audio_bytes: bytes,
        filename: str,
        content_type: str,
        requested_model: str = "whisper-1",
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> Tuple[str, Dict[str, str]]:
        start = time.perf_counter()
        keys = self.db.list_keys(enabled_only=True)
        if not keys:
            raise UpstreamError("No enabled Gemini API keys configured.", status_code=503, retryable=False)

        # Ordered transcription plan:
        # 1) gemini-transcribe-1 (if available)
        # 2) gemini-3.5-flash-lite (high-TPM multimodal audio understanding)
        # 3) gemini-transcribe-live-1 (Unlimited RPD WS bridge)
        plan = [
            ("gemini-transcribe-1", "rest"),
            ("gemini-3.5-flash-lite", "rest"),
            ("gemini-transcribe-live-1", "live-ws"),
        ]
        if requested_model == "gemini-transcribe-live-1":
            plan = [("gemini-transcribe-live-1", "live-ws")]

        attempts = 0
        last_err: Optional[UpstreamError] = None
        for model_id, mode in plan:
            for key in keys:
                if self.db.get_cooldown(key.id, model_id) is not None:
                    continue
                attempts += 1
                try:
                    if mode == "live-ws":
                        text = await self.audio_adapter.transcribe_live_ws(
                            api_key=key.api_key,
                            audio_bytes=audio_bytes,
                            filename=filename,
                            language=language,
                            prompt=prompt,
                        )
                    else:
                        text = await self.audio_adapter.transcribe_rest(
                            api_key=key.api_key,
                            model_id=model_id,
                            audio_bytes=audio_bytes,
                            content_type=content_type,
                            language=language,
                            prompt=prompt,
                        )
                    self.db.record_usage(key.id, model_id, max(100, len(audio_bytes) // 500))
                    self.db.bump_key_stats(key.id, is_error=False)
                    self.db.log_request(
                        endpoint="/v1/audio/transcriptions",
                        requested_model=requested_model,
                        routed_model=model_id,
                        tier="audio",
                        transport=mode,
                        classifier="explicit",
                        key_label=key.label,
                        status_code=200,
                        latency_ms=int((time.perf_counter() - start) * 1000),
                        attempts=attempts,
                    )
                    headers = self._build_headers(requested_model, model_id, "audio", mode, "explicit", attempts)
                    return text, headers
                except UpstreamError as exc:
                    last_err = exc
                    self.db.bump_key_stats(key.id, is_error=True, last_error=exc.message)
                    if exc.retryable:
                        self.scheduler.mark_error(key.id, model_id, exc.status_code, exc.raw_body or exc.message)
                        continue
                    raise
        raise last_err or UpstreamError("Audio transcription failed on all backends", status_code=502)
