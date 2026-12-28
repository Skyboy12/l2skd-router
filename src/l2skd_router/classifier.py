"""Hybrid Smart Router Classifier: deterministic guards + Gemini Decisions API + heuristic."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from google import genai

from .config import TIER_POOLS
from .quota import QuotaScheduler

CODE_OR_REASONING_RE = re.compile(
    r"(```|traceback|exception|refactor|architect|algorithm|proof|theorem|"
    r"big-?o|complexity|benchmark|sql|regex|kubernetes|terraform|dockerfile|"
    r"viết code|lập trình|sửa lỗi|phân tích sâu|tối ưu|thiết kế hệ thống)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ClassificationResult:
    tier: str  # "fast" | "balanced" | "smart" | "unlimited-live"
    source: str  # "rule" | "decision-api" | "heuristic" | "cache" | "explicit"
    confidence: float = 1.0
    model_used: Optional[str] = None


class SmartClassifier:
    """Classifies chat requests to preserve scarce Flash Lite / 20-RPD quotas."""

    def __init__(
        self,
        scheduler: QuotaScheduler,
        *,
        timeout_seconds: float = 2.5,
        cache_ttl_seconds: float = 300.0,
        client_factory: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.scheduler = scheduler
        self.timeout_seconds = timeout_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._client_factory = client_factory or (
            lambda api_key: genai.Client(
                api_key=api_key, http_options={"api_version": "v1beta"}
            )
        )
        self._cache: Dict[str, Tuple[float, ClassificationResult]] = {}

    @staticmethod
    def _prompt_excerpt(messages: List[Dict[str, Any]]) -> str:
        parts: List[str] = []
        for msg in messages[-3:]:
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(f"{msg.get('role', 'user')}: {content[:500]}")
            elif isinstance(content, list):
                texts = [
                    str(p.get("text", ""))
                    for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                ]
                if texts:
                    parts.append(f"{msg.get('role', 'user')}: {' '.join(texts)[:500]}")
        return "\n".join(parts)[:1200]

    def _get_cached(self, digest: str) -> Optional[ClassificationResult]:
        entry = self._cache.get(digest)
        if not entry:
            return None
        expires, res = entry
        if expires <= time.time():
            self._cache.pop(digest, None)
            return None
        return ClassificationResult(
            tier=res.tier,
            source="cache",
            confidence=res.confidence,
            model_used=res.model_used,
        )

    def _put_cached(self, digest: str, result: ClassificationResult) -> None:
        if len(self._cache) > 512:
            # Drop oldest arbitrary entries
            now = time.time()
            self._cache = {k: v for k, v in self._cache.items() if v[0] > now}
        self._cache[digest] = (time.time() + self.cache_ttl_seconds, result)

    def heuristic_tier(self, excerpt: str, est_tokens: int) -> ClassificationResult:
        if est_tokens > 4000:
            return ClassificationResult(tier="balanced", source="heuristic", confidence=0.8)
        if CODE_OR_REASONING_RE.search(excerpt) and len(excerpt) > 120:
            return ClassificationResult(tier="balanced", source="heuristic", confidence=0.7)
        return ClassificationResult(tier="fast", source="heuristic", confidence=0.75)

    async def _classify_with_decisions_api(
        self, excerpt: str, est_tokens: int
    ) -> Optional[ClassificationResult]:
        decision_models = self.scheduler.build_model_list(TIER_POOLS["decisions"])
        candidates = self.scheduler.pick_candidates(
            decision_models, est_tokens=max(50, est_tokens // 4), enforce_capabilities=False
        )
        if not candidates:
            return None

        slot = candidates[0]
        client = self._client_factory(slot.key.api_key)
        questions = {
            "route_tier": {
                "type": "choice",
                "instructions": (
                    "Select the cheapest sufficient model tier for this user prompt."
                ),
                "criteria": {
                    "fast": "Simple Q&A, translation, rewriting, greetings, summaries, short chat.",
                    "balanced": "Coding, debugging, structured output, moderate reasoning, long docs.",
                    "smart": "Hard math, complex system architecture, multi-step hard research/debugging.",
                },
            }
        }
        try:
            resp = await asyncio.wait_for(
                asyncio.to_thread(
                    client.decisions.create,
                    model=f"models/{slot.model.id}",
                    input=excerpt,
                    questions=questions,
                    api_version="v1beta",
                ),
                timeout=self.timeout_seconds,
            )
            self.scheduler.db.record_usage(slot.key.id, slot.model.id, max(20, len(excerpt) // 4))
            answers = getattr(resp, "answers", None) or {}
            ans = answers.get("route_tier")
            choice = getattr(ans, "choice", None) if ans is not None else None
            conf = float(getattr(ans, "confidence", 0.0) or 0.0) if ans is not None else 0.0
            if choice in ("fast", "balanced", "smart"):
                return ClassificationResult(
                    tier=choice,
                    source="decision-api",
                    confidence=conf,
                    model_used=slot.model.id,
                )
        except Exception:
            return None
        return None

    async def classify(
        self,
        messages: List[Dict[str, Any]],
        *,
        est_tokens: int,
        require_tools: bool,
        require_json: bool,
        require_vision: bool,
        enable_decision_api: bool = True,
    ) -> ClassificationResult:
        # 1. Deterministic guards (0ms)
        if require_tools or require_json or require_vision or est_tokens > 7500:
            return ClassificationResult(tier="balanced", source="rule", confidence=1.0)

        excerpt = self._prompt_excerpt(messages)
        if est_tokens < 60 and not CODE_OR_REASONING_RE.search(excerpt):
            return ClassificationResult(tier="fast", source="rule", confidence=0.98)

        # 2. Cache check
        digest = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()[:16]
        cached = self._get_cached(digest)
        if cached:
            return cached

        # 3. Gemini Decisions API (20K RPD free, 0 output tokens)
        if enable_decision_api and excerpt.strip():
            decided = await self._classify_with_decisions_api(excerpt, est_tokens)
            if decided is not None:
                self._put_cached(digest, decided)
                return decided

        # 4. Deterministic fallback heuristic
        fallback = self.heuristic_tier(excerpt, est_tokens)
        self._put_cached(digest, fallback)
        return fallback
