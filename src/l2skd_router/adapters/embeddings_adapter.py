"""OpenAI-compatible /v1/embeddings adapter for Gemini Embedding 1 & 2.

CRITICAL: Never cross-fallback between gemini-embedding-2 and gemini-embedding-001
because their vector spaces are incompatible.
"""

from __future__ import annotations

from typing import Any, Dict

import httpx

from ..config import GEMINI_OPENAI_BASE_URL
from .base import UpstreamCompletion, UpstreamError
from .rest_adapter import _classify_http_error


class EmbeddingsAdapter:
    def __init__(self, timeout_seconds: float = 60.0) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds, connect=15.0))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def create_embeddings(
        self,
        *,
        api_key: str,
        model_id: str,
        request_body: Dict[str, Any],
    ) -> UpstreamCompletion:
        url = f"{GEMINI_OPENAI_BASE_URL}/embeddings"
        payload: Dict[str, Any] = {
            "model": model_id,
            "input": request_body["input"],
        }
        if request_body.get("encoding_format"):
            payload["encoding_format"] = request_body["encoding_format"]
        if request_body.get("dimensions") is not None:
            payload["dimensions"] = request_body["dimensions"]

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        try:
            resp = await self._client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise UpstreamError(
                f"Network error contacting Gemini Embeddings API: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc

        if resp.status_code >= 400:
            raise _classify_http_error(resp.status_code, resp.text)

        data = resp.json()
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        tt = int(usage.get("total_tokens") or pt)
        data["model"] = model_id
        return UpstreamCompletion(
            payload=data,
            prompt_tokens=pt,
            completion_tokens=0,
            total_tokens=tt,
            raw_model=model_id,
        )
