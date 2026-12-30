"""Normalized adapter interfaces and error types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class UpstreamError(Exception):
    """Represents a failure from an upstream Gemini REST or WebSocket call."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        retryable: bool = True,
        raw_body: str = "",
        error_type: str = "upstream_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.raw_body = raw_body
        self.error_type = error_type


@dataclass
class UpstreamCompletion:
    payload: Dict[str, Any]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    raw_model: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)
