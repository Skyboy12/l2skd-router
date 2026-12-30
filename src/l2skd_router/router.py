"""Core Router orchestration: Smart classification, load balancing, failover, and logging."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from .adapters.audio_adapter import AudioAdapter
from .adapters.base import UpstreamCompletion, UpstreamError
from .adapters.embeddings_adapter import EmbeddingsAdapter
from .adapters.live_ws_adapter import LiveWsAdapter
from .adapters.rest_adapter import RestAdapter
from .auth import ClientAuthContext
from .classifier import ClassificationResult, SmartClassifier
from .config import MODEL_ALIASES, MODEL_CATALOG, TIER_POOLS, ModelSpec, Settings
from .db import RouterDB
from .quota import (
    VALID_STRATEGIES,
    QuotaScheduler,
    compute_affinity_key,
    estimate_tokens,
    inspect_request_requirements,
)
from .response_cache import ResponseCache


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
        self.live_adapter = live_adapter or LiveWsAdapter(
            timeout_seconds=settings.live_ws_timeout_seconds,
            idle_ttl_seconds=settings.live_session_idle_ttl_seconds,
            resumption_ttl_seconds=settings.live_resumption_ttl_seconds,
            max_sessions=settings.live_pool_max_sessions,
            enable_pool=settings.enable_live_session_pool,
            db=db,
        )
        self.embeddings_adapter = embeddings_adapter or EmbeddingsAdapter()
        self.audio_adapter = audio_adapter or AudioAdapter()
        self.classifier = classifier or SmartClassifier(
            self.scheduler, timeout_seconds=settings.decision_timeout_seconds
        )
        self.response_cache = ResponseCache(max_entries=1024)
        self._responses_store = ResponseCache(max_entries=512)

    def store_response(self, resp_id: str, response_obj: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
        self._responses_store.set(f"resp:{resp_id}", (response_obj, messages), ttl_seconds=3600)

    def get_response(self, resp_id: str) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
        return self._responses_store.get(f"resp:{resp_id}")

    def delete_response(self, resp_id: str) -> bool:
        key = f"resp:{resp_id}"
        with self._responses_store._lock:
            return self._responses_store._store.pop(key, None) is not None

    async def aclose(self) -> None:
        await self.rest_adapter.aclose()
        await self.embeddings_adapter.aclose()
        if hasattr(self.live_adapter, "aclose"):
            await self.live_adapter.aclose()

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

    def get_lb_strategy(self) -> str:
        val = (self.db.get_setting("lb_strategy") or self.settings.lb_strategy or "round_robin").strip()
        return val if val in VALID_STRATEGIES else "round_robin"

    def is_model_round_robin_enabled(self) -> bool:
        val = self.db.get_setting("enable_model_round_robin")
        if val is None:
            return self.settings.enable_model_round_robin
        return val.lower() in ("1", "true", "yes", "on")

    def is_cache_affinity_enabled(self) -> bool:
        val = self.db.get_setting("enable_cache_affinity")
        if val is None:
            return self.settings.enable_cache_affinity
        return val.lower() in ("1", "true", "yes", "on")

    def is_live_session_pool_enabled(self) -> bool:
        val = self.db.get_setting("enable_live_session_pool")
        if val is None:
            return self.settings.enable_live_session_pool
        return val.lower() in ("1", "true", "yes", "on")

    def is_response_cache_enabled(self) -> bool:
        val = self.db.get_setting("enable_response_cache")
        if val is None:
            return self.settings.enable_response_cache
        return val.lower() in ("1", "true", "yes", "on")

    def is_chat_response_cache_enabled(self) -> bool:
        val = self.db.get_setting("enable_chat_response_cache")
        if val is None:
            return self.settings.enable_chat_response_cache
        return val.lower() in ("1", "true", "yes", "on")

    def is_fallback_unknown_model_enabled(self) -> bool:
        val = self.db.get_setting("fallback_unknown_model_to_auto")
        if val is None:
            return self.settings.fallback_unknown_model_to_auto
        return val.lower() in ("1", "true", "yes", "on")

    def is_prefer_live_for_plain_text_enabled(self) -> bool:
        val = self.db.get_setting("prefer_live_for_plain_text")
        if val is None:
            return self.settings.prefer_live_for_plain_text
        return val.lower() in ("1", "true", "yes", "on")

    @staticmethod
    def _enforce_client_model_access(
        requested_model: str, client_auth: Optional[ClientAuthContext]
    ) -> None:
        if client_auth is None or not client_auth.allowed_models:
            return
        if "*" in client_auth.allowed_models:
            return
        if requested_model not in client_auth.allowed_models:
            raise UpstreamError(
                f"Client key '{client_auth.name}' is not permitted to use model '{requested_model}'.",
                status_code=403,
                retryable=False,
                error_type="permission_error",
            )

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
        prefer_live = self.is_prefer_live_for_plain_text_enabled() and not has_structured_or_media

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
            elif prefer_live:
                chain = ["unlimited-live", "fast", "balanced", "smart"]
            else:
                chain = ["fast", "balanced", "unlimited-live", "smart"]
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
            chain = list(MODEL_ALIASES[req])
            if not prefer_live and chain and chain[0] == "unlimited-live":
                chain = [t for t in chain if t != "unlimited-live"] + ["unlimited-live"]
            cls = ClassificationResult(tier=chain[0], source="explicit")
            return self.scheduler.build_model_list(chain, allow_live=allow_live), cls

        if req in MODEL_CATALOG:
            spec = MODEL_CATALOG[req]
            cls = ClassificationResult(tier=spec.tier, source="explicit")
            return [spec], cls

        # OpenAI dated/variant prefix matching
        prefix_map = (
            ("gpt-4o-mini", ["unlimited-live", "fast", "balanced", "smart"]),
            ("gpt-4o-", ["balanced", "smart", "fast", "unlimited-live"]),
            ("gpt-4.1-nano", ["unlimited-live", "fast", "balanced", "smart"]),
            ("gpt-4.1-", ["balanced", "smart", "unlimited-live"]),
            ("gpt-4-", ["balanced", "smart", "unlimited-live"]),
            ("gpt-3.5-", ["unlimited-live", "fast", "balanced", "smart"]),
            ("o1-", ["smart", "balanced", "unlimited-live"]),
            ("o3-", ["smart", "balanced", "unlimited-live"]),
            ("o4-", ["smart", "balanced", "unlimited-live"]),
        )
        for prefix, chain in prefix_map:
            if req.startswith(prefix):
                chain_copy = list(chain)
                if not prefer_live and chain_copy[0] == "unlimited-live":
                    chain_copy = [t for t in chain_copy if t != "unlimited-live"] + ["unlimited-live"]
                cls = ClassificationResult(tier=chain_copy[0], source="alias")
                return self.scheduler.build_model_list(chain_copy, allow_live=allow_live), cls

        if self.is_fallback_unknown_model_enabled():
            return await self._resolve_chat_plan(
                "auto",
                messages,
                est_tokens=est_tokens,
                require_tools=require_tools,
                require_json=require_json,
                require_vision=require_vision,
            )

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
        strategy: str = "round_robin",
        key_label: str = "",
        cache_affinity_status: str = "off",
        live_session_mode: Optional[str] = None,
        response_cache_status: str = "bypass",
    ) -> Dict[str, str]:
        headers = {
            "X-Router-Requested-Model": requested_model,
            "X-Router-Selected-Model": selected_model,
            "X-Router-Tier": tier,
            "X-Router-Transport": transport,
            "X-Router-Classifier": classifier_source,
            "X-Router-Attempts": str(attempts),
            "X-Router-Strategy": strategy,
            "X-Router-Key": key_label,
            "X-Router-Cache-Affinity": cache_affinity_status,
            "X-Router-Response-Cache": response_cache_status,
        }
        if live_session_mode:
            headers["X-Router-Live-Session"] = live_session_mode
        return headers

    async def route_chat_completion(
        self,
        request_body: Dict[str, Any],
        client_auth: Optional[ClientAuthContext] = None,
        *,
        bypass_response_cache: bool = False,
        force_chat_cache: bool = False,
    ) -> RouteResponse:
        start = time.perf_counter()
        requested_model = str(request_body.get("model") or "auto")
        client_name = client_auth.name if client_auth else None
        self._enforce_client_model_access(requested_model, client_auth)

        messages = request_body.get("messages") or []
        stream = bool(request_body.get("stream", False))
        temp = request_body.get("temperature")
        should_check_chat_cache = (
            not stream
            and not bypass_response_cache
            and (force_chat_cache or (self.is_chat_response_cache_enabled() and temp == 0))
        )
        chat_cache_key: Optional[str] = None
        if should_check_chat_cache:
            chat_cache_key = self.response_cache.make_key(
                "chat",
                {
                    "model": requested_model,
                    "messages": messages,
                    "tools": request_body.get("tools"),
                    "response_format": request_body.get("response_format"),
                    "temperature": temp,
                    "max_tokens": request_body.get("max_tokens") or request_body.get("max_completion_tokens"),
                },
            )
            cached_entry = self.response_cache.get(chat_cache_key)
            if cached_entry is not None:
                comp_payload, sel_model, sel_tier, sel_transport, prompt_t, comp_t = cached_entry
                self.db.log_request(
                    endpoint="/v1/chat/completions",
                    requested_model=requested_model,
                    routed_model=sel_model,
                    tier=sel_tier,
                    transport=sel_transport,
                    classifier="cache",
                    key_label="cache",
                    client_key_name=client_name,
                    status_code=200,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                    prompt_tokens=prompt_t,
                    completion_tokens=comp_t,
                    cached_tokens=prompt_t,
                    attempts=0,
                )
                headers = self._build_headers(
                    requested_model,
                    sel_model,
                    sel_tier,
                    sel_transport,
                    "cache",
                    0,
                    strategy=self.get_lb_strategy(),
                    key_label="cache",
                    cache_affinity_status="off",
                    response_cache_status="hit",
                )
                return RouteResponse(
                    headers=headers,
                    completion=UpstreamCompletion(
                        payload=comp_payload,
                        prompt_tokens=prompt_t,
                        completion_tokens=comp_t,
                        total_tokens=prompt_t + comp_t,
                        cached_tokens=prompt_t,
                        raw_model=sel_model,
                    ),
                )

        if hasattr(self.live_adapter, "enable_pool"):
            self.live_adapter.enable_pool = self.is_live_session_pool_enabled()
        est_tokens = estimate_tokens(messages, request_body.get("tools"))
        require_tools, require_json, require_vision = inspect_request_requirements(
            messages,
            request_body.get("tools"),
            request_body.get("response_format"),
            functions=request_body.get("functions"),
        )
        strategy = self.get_lb_strategy()
        model_rr = self.is_model_round_robin_enabled()
        affinity_key = (
            compute_affinity_key(
                requested_model,
                request_body,
                est_tokens=est_tokens,
                always_pin=requested_model in ("unlimited-live", "live", "live-thinking"),
            )
            if self.is_cache_affinity_enabled()
            else None
        )
        pinned_slot = self.scheduler.get_affinity(affinity_key) if affinity_key else None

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
            strategy=strategy,
            model_round_robin=model_rr,
            affinity_key=affinity_key,
        )
        if not candidates and requested_model in MODEL_CATALOG:
            candidates = self.scheduler.pick_candidates(
                models,
                est_tokens=est_tokens,
                enforce_capabilities=False,
                strategy=strategy,
                model_round_robin=False,
                affinity_key=affinity_key,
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
                client_key_name=client_name,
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
                    log_id_holder = {"id": 0}

                    def _on_stream_done(prompt_t: int, comp_t: int, cached_t: int = 0) -> None:
                        total_ms = int((time.perf_counter() - start) * 1000)
                        if log_id_holder["id"]:
                            self.db.update_request_log_tokens(
                                log_id_holder["id"],
                                prompt_tokens=prompt_t if prompt_t > 0 else est_tokens,
                                completion_tokens=comp_t,
                                cached_tokens=cached_t,
                                latency_ms=total_ms,
                            )
                        self.db.record_key_latency(key.id, total_ms)

                    live_meta: Dict[str, Any] = {}
                    stream_kwargs: Dict[str, Any] = {
                        "api_key": key.api_key,
                        "model_spec": spec,
                        "request_body": request_body,
                        "exposed_model": requested_model,
                        "on_complete": _on_stream_done,
                    }
                    if spec.transport == "live-ws":
                        stream_kwargs["meta_out"] = live_meta
                    try:
                        _, sse_gen = await adapter.open_stream(**stream_kwargs)
                    except TypeError:
                        stream_kwargs.pop("meta_out", None)
                        _, sse_gen = await adapter.open_stream(**stream_kwargs)
                    live_mode = live_meta.get("live_mode") if spec.transport == "live-ws" else None
                    live_cached_tok = int(live_meta.get("cached_tokens") or 0) if spec.transport == "live-ws" else 0
                    affinity_status = (
                        "off"
                        if not affinity_key
                        else ("hit" if pinned_slot == (key.id, spec.id) else "miss")
                    )
                    if affinity_key:
                        self.scheduler.set_affinity(
                            affinity_key,
                            key.id,
                            spec.id,
                            ttl_seconds=self.settings.cache_affinity_ttl_seconds,
                        )
                    elif spec.transport == "live-ws" and self.is_cache_affinity_enabled():
                        fallback_aff = compute_affinity_key(
                            requested_model,
                            request_body,
                            est_tokens=est_tokens,
                            always_pin=True,
                        )
                        if fallback_aff:
                            self.scheduler.set_affinity(
                                fallback_aff,
                                key.id,
                                spec.id,
                                ttl_seconds=self.settings.cache_affinity_ttl_seconds,
                            )
                    self.db.record_usage(key.id, spec.id, max(1, est_tokens - live_cached_tok))
                    self.db.bump_key_stats(key.id, is_error=False)
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    self.db.record_key_latency(key.id, latency_ms)
                    log_id_holder["id"] = self.db.log_request(
                        endpoint="/v1/chat/completions",
                        requested_model=requested_model,
                        routed_model=spec.id,
                        tier=spec.tier,
                        transport=spec.transport,
                        classifier=cls.source,
                        key_label=key.label,
                        client_key_name=client_name,
                        status_code=200,
                        latency_ms=latency_ms,
                        prompt_tokens=est_tokens,
                        cached_tokens=live_cached_tok,
                        attempts=attempts,
                    )
                    headers = self._build_headers(
                        requested_model,
                        spec.id,
                        spec.tier,
                        spec.transport,
                        cls.source,
                        attempts,
                        strategy=strategy,
                        key_label=key.label,
                        cache_affinity_status=affinity_status,
                        live_session_mode=live_mode,
                        response_cache_status="bypass",
                    )
                    return RouteResponse(headers=headers, stream=sse_gen)

                completion = await adapter.create_completion(
                    api_key=key.api_key,
                    model_spec=spec,
                    request_body=request_body,
                    exposed_model=requested_model,
                )
                live_mode = (
                    completion.extra.get("live_mode")
                    if spec.transport == "live-ws" and isinstance(completion.extra, dict)
                    else None
                )
                affinity_status = (
                    "off"
                    if not affinity_key
                    else ("hit" if pinned_slot == (key.id, spec.id) else "miss")
                )
                if affinity_key:
                    self.scheduler.set_affinity(
                        affinity_key,
                        key.id,
                        spec.id,
                        ttl_seconds=self.settings.cache_affinity_ttl_seconds,
                    )
                elif spec.transport == "live-ws" and self.is_cache_affinity_enabled():
                    fallback_aff = compute_affinity_key(
                        requested_model,
                        request_body,
                        est_tokens=est_tokens,
                        always_pin=True,
                    )
                    if fallback_aff:
                        self.scheduler.set_affinity(
                            fallback_aff,
                            key.id,
                            spec.id,
                            ttl_seconds=self.settings.cache_affinity_ttl_seconds,
                        )
                if chat_cache_key is not None:
                    self.response_cache.set(
                        chat_cache_key,
                        (
                            completion.payload,
                            spec.id,
                            spec.tier,
                            spec.transport,
                            completion.prompt_tokens,
                            completion.completion_tokens,
                        ),
                        ttl_seconds=300,
                    )
                total_tok = completion.total_tokens or est_tokens
                latency_ms = int((time.perf_counter() - start) * 1000)
                self.db.record_usage(key.id, spec.id, max(1, total_tok - completion.cached_tokens))
                self.db.bump_key_stats(key.id, is_error=False)
                self.db.record_key_latency(key.id, latency_ms)
                self.db.log_request(
                    endpoint="/v1/chat/completions",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier=spec.tier,
                    transport=spec.transport,
                    classifier=cls.source,
                    key_label=key.label,
                    client_key_name=client_name,
                    status_code=200,
                    latency_ms=latency_ms,
                    prompt_tokens=completion.prompt_tokens,
                    completion_tokens=completion.completion_tokens,
                    cached_tokens=completion.cached_tokens,
                    attempts=attempts,
                )
                headers = self._build_headers(
                    requested_model,
                    spec.id,
                    spec.tier,
                    spec.transport,
                    cls.source,
                    attempts,
                    strategy=strategy,
                    key_label=key.label,
                    cache_affinity_status=affinity_status,
                    live_session_mode=live_mode,
                    response_cache_status="miss" if chat_cache_key is not None else "bypass",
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
                    client_key_name=client_name,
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
            client_key_name=client_name,
            status_code=err.status_code,
            latency_ms=int((time.perf_counter() - start) * 1000),
            attempts=attempts,
            error=err.message,
        )
        raise err

    async def route_embeddings(
        self,
        request_body: Dict[str, Any],
        client_auth: Optional[ClientAuthContext] = None,
        *,
        bypass_response_cache: bool = False,
    ) -> RouteResponse:
        start = time.perf_counter()
        requested_model = str(request_body.get("model") or "gemini-embedding-2")
        client_name = client_auth.name if client_auth else None
        self._enforce_client_model_access(requested_model, client_auth)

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
        use_cache = self.is_response_cache_enabled() and not bypass_response_cache
        cache_key: Optional[str] = None
        if use_cache:
            cache_key = self.response_cache.make_key(
                "embeddings",
                {
                    "model": spec.id,
                    "input": inp,
                    "dimensions": request_body.get("dimensions"),
                    "encoding_format": request_body.get("encoding_format") or "float",
                },
            )
            cached = self.response_cache.get(cache_key)
            if cached is not None:
                comp_payload, prompt_t = cached
                self.db.log_request(
                    endpoint="/v1/embeddings",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier="embeddings",
                    transport="embeddings",
                    classifier="cache",
                    key_label="cache",
                    client_key_name=client_name,
                    status_code=200,
                    latency_ms=int((time.perf_counter() - start) * 1000),
                    prompt_tokens=prompt_t,
                    cached_tokens=prompt_t,
                    attempts=0,
                )
                headers = self._build_headers(
                    requested_model,
                    spec.id,
                    "embeddings",
                    "embeddings",
                    "cache",
                    0,
                    strategy=self.get_lb_strategy(),
                    key_label="cache",
                    response_cache_status="hit",
                )
                return RouteResponse(
                    headers=headers,
                    completion=UpstreamCompletion(
                        payload=comp_payload,
                        prompt_tokens=prompt_t,
                        total_tokens=prompt_t,
                        cached_tokens=prompt_t,
                        raw_model=spec.id,
                    ),
                )

        strategy = self.get_lb_strategy()
        candidates = self.scheduler.pick_candidates(
            [spec], est_tokens=est_tokens, enforce_capabilities=False, strategy=strategy
        )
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
                if cache_key is not None:
                    self.response_cache.set(
                        cache_key,
                        (comp.payload, comp.prompt_tokens or est_tokens),
                        ttl_seconds=3600,
                    )
                latency_ms = int((time.perf_counter() - start) * 1000)
                self.db.record_usage(slot.key.id, spec.id, comp.total_tokens or est_tokens)
                self.db.bump_key_stats(slot.key.id, is_error=False)
                self.db.record_key_latency(slot.key.id, latency_ms)
                self.db.log_request(
                    endpoint="/v1/embeddings",
                    requested_model=requested_model,
                    routed_model=spec.id,
                    tier="embeddings",
                    transport="embeddings",
                    classifier="explicit",
                    key_label=slot.key.label,
                    client_key_name=client_name,
                    status_code=200,
                    latency_ms=latency_ms,
                    prompt_tokens=comp.prompt_tokens,
                    attempts=idx,
                )
                headers = self._build_headers(
                    requested_model,
                    spec.id,
                    "embeddings",
                    "embeddings",
                    "explicit",
                    idx,
                    strategy=strategy,
                    key_label=slot.key.label,
                    response_cache_status="miss" if cache_key is not None else "bypass",
                )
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
        client_auth: Optional[ClientAuthContext] = None,
    ) -> Tuple[str, Dict[str, str]]:
        start = time.perf_counter()
        client_name = client_auth.name if client_auth else None
        self._enforce_client_model_access(requested_model, client_auth)
        keys = self.db.list_keys(enabled_only=True)
        if not keys:
            raise UpstreamError("No enabled Gemini API keys configured.", status_code=503, retryable=False)

        plan = [
            ("gemini-transcribe-1", "rest"),
            ("gemini-3.5-flash-lite", "rest"),
            ("gemini-transcribe-live-1", "live-ws"),
        ]
        if requested_model == "gemini-transcribe-live-1":
            plan = [("gemini-transcribe-live-1", "live-ws")]

        strategy = self.get_lb_strategy()
        attempts = 0
        last_err: Optional[UpstreamError] = None
        for model_id, mode in plan:
            spec = MODEL_CATALOG.get(model_id)
            ordered_keys = (
                [s.key for s in self.scheduler.pick_candidates([spec], enforce_capabilities=False, strategy=strategy)]
                if spec
                else keys
            )
            for key in ordered_keys:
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
                    latency_ms = int((time.perf_counter() - start) * 1000)
                    self.db.record_usage(key.id, model_id, max(100, len(audio_bytes) // 500))
                    self.db.bump_key_stats(key.id, is_error=False)
                    self.db.record_key_latency(key.id, latency_ms)
                    self.db.log_request(
                        endpoint="/v1/audio/transcriptions",
                        requested_model=requested_model,
                        routed_model=model_id,
                        tier="audio",
                        transport=mode,
                        classifier="explicit",
                        key_label=key.label,
                        client_key_name=client_name,
                        status_code=200,
                        latency_ms=latency_ms,
                        attempts=attempts,
                    )
                    headers = self._build_headers(
                        requested_model,
                        model_id,
                        "audio",
                        mode,
                        "explicit",
                        attempts,
                        strategy=strategy,
                        key_label=key.label,
                    )
                    return text, headers
                except UpstreamError as exc:
                    last_err = exc
                    self.db.bump_key_stats(key.id, is_error=True, last_error=exc.message)
                    if exc.retryable:
                        self.scheduler.mark_error(key.id, model_id, exc.status_code, exc.raw_body or exc.message)
                        continue
                    raise
        raise last_err or UpstreamError("Audio transcription failed on all backends", status_code=502)

    async def route_speech(
        self,
        *,
        text: str,
        requested_model: str = "tts-1",
        voice: str = "alloy",
        response_format: str = "mp3",
        instructions: Optional[str] = None,
        client_auth: Optional[ClientAuthContext] = None,
        bypass_response_cache: bool = False,
    ) -> Tuple[bytes, str, Dict[str, str]]:
        start = time.perf_counter()
        client_name = client_auth.name if client_auth else None
        self._enforce_client_model_access(requested_model, client_auth)

        # Resolve model chain
        if requested_model in ("gemini-3.8-flash-tts", "tts-1-hd"):
            models = [MODEL_CATALOG["gemini-3.8-flash-tts"], MODEL_CATALOG["gemini-3.8-flash-lite-tts"]]
        elif requested_model in ("gemini-3.8-flash-lite-tts", "tts-1", "gpt-4o-mini-tts"):
            models = [MODEL_CATALOG["gemini-3.8-flash-lite-tts"], MODEL_CATALOG["gemini-3.8-flash-tts"]]
        else:
            models = [MODEL_CATALOG["gemini-3.8-flash-lite-tts"], MODEL_CATALOG["gemini-3.8-flash-tts"]]

        use_cache = self.is_response_cache_enabled() and not bypass_response_cache
        cache_key: Optional[str] = None
        if use_cache:
            cache_key = self.response_cache.make_key(
                "tts",
                {
                    "model": models[0].id,
                    "input": text,
                    "voice": voice.lower(),
                    "format": response_format.lower(),
                    "instructions": instructions or "",
                },
            )
            cached = self.response_cache.get(cache_key)
            if cached is not None:
                audio_bytes, mime_type, sel_model = cached
                headers = self._build_headers(
                    requested_model,
                    sel_model,
                    "tts",
                    "audio",
                    "cache",
                    0,
                    strategy=self.get_lb_strategy(),
                    key_label="cache",
                    response_cache_status="hit",
                )
                return audio_bytes, mime_type, headers

        strategy = self.get_lb_strategy()
        est_tokens = max(1, len(text) // 4)
        candidates = self.scheduler.pick_candidates(
            models, est_tokens=est_tokens, enforce_capabilities=False, strategy=strategy
        )
        if not candidates:
            raise UpstreamError(
                "No available Gemini API key slot for TTS.",
                status_code=429,
                retryable=False,
                error_type="rate_limit_error",
            )

        last_err: Optional[UpstreamError] = None
        for idx, slot in enumerate(candidates, start=1):
            try:
                audio_bytes, mime_type = await self.audio_adapter.synthesize_speech(
                    api_key=slot.key.api_key,
                    model_id=slot.model.id,
                    text=text,
                    voice=voice,
                    response_format=response_format,
                    instructions=instructions,
                )
                if cache_key is not None:
                    self.response_cache.set(
                        cache_key, (audio_bytes, mime_type, slot.model.id), ttl_seconds=3600
                    )
                latency_ms = int((time.perf_counter() - start) * 1000)
                self.db.record_usage(slot.key.id, slot.model.id, est_tokens)
                self.db.bump_key_stats(slot.key.id, is_error=False)
                self.db.record_key_latency(slot.key.id, latency_ms)
                self.db.log_request(
                    endpoint="/v1/audio/speech",
                    requested_model=requested_model,
                    routed_model=slot.model.id,
                    tier="tts",
                    transport="audio",
                    classifier="explicit",
                    key_label=slot.key.label,
                    client_key_name=client_name,
                    status_code=200,
                    latency_ms=latency_ms,
                    prompt_tokens=est_tokens,
                    attempts=idx,
                )
                headers = self._build_headers(
                    requested_model,
                    slot.model.id,
                    "tts",
                    "audio",
                    "explicit",
                    idx,
                    strategy=strategy,
                    key_label=slot.key.label,
                    response_cache_status="miss" if cache_key is not None else "bypass",
                )
                return audio_bytes, mime_type, headers
            except UpstreamError as exc:
                last_err = exc
                self.db.bump_key_stats(slot.key.id, is_error=True, last_error=exc.message)
                if exc.retryable:
                    self.scheduler.mark_error(
                        slot.key.id, slot.model.id, exc.status_code, exc.raw_body or exc.message
                    )
                    continue
                raise
        raise last_err or UpstreamError("TTS synthesis failed on all backends", status_code=502)
