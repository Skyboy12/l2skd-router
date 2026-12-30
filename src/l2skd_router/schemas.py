"""OpenAI-compatible Pydantic schemas and Admin API request models."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

LoadBalanceStrategy = Literal[
    "round_robin",
    "weighted_round_robin",
    "least_loaded",
    "fill_first",
]


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    parallel_tool_calls: Optional[bool] = None
    response_format: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None
    user: Optional[str] = None
    reasoning_effort: Optional[str] = None
    prompt_cache_key: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "gemini-embedding-2"
    input: Union[str, List[str], List[int], List[List[int]]]
    encoding_format: Optional[Literal["float", "base64"]] = "float"
    dimensions: Optional[int] = None
    user: Optional[str] = None


class DecisionRequest(BaseModel):
    model: str = "gemini-decision-2"
    input: Union[str, Dict[str, Any], List[Any]]
    questions: Dict[str, Dict[str, Any]]


class AddKeyRequest(BaseModel):
    api_key: str = Field(..., min_length=10)
    label: Optional[str] = None
    weight: int = Field(default=1, ge=1, le=100)


class BulkAddKeysRequest(BaseModel):
    raw_text: str = Field(..., min_length=10)
    default_weight: int = Field(default=1, ge=1, le=100)


class UpdateKeyRequest(BaseModel):
    label: Optional[str] = None
    enabled: Optional[bool] = None
    weight: Optional[int] = Field(default=None, ge=1, le=100)


class UpdateConfigRequest(BaseModel):
    enable_decision_classifier: Optional[bool] = None
    enable_live_fallback: Optional[bool] = None
    lb_strategy: Optional[LoadBalanceStrategy] = None
    enable_model_round_robin: Optional[bool] = None
    enable_cache_affinity: Optional[bool] = None
    enable_live_session_pool: Optional[bool] = None
    enable_response_cache: Optional[bool] = None
    enable_chat_response_cache: Optional[bool] = None
    prefer_live_for_plain_text: Optional[bool] = None


class LoginRequest(BaseModel):
    username: str = Field(default="admin", max_length=64)
    password: str = Field(..., min_length=1, max_length=512)
    remember: bool = False


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=512)
    new_password: str = Field(..., min_length=8, max_length=512)


class ClientKeyCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    rpm_limit: int = Field(default=0, ge=0, le=100000)
    allowed_models: Optional[List[str]] = None


class ClientKeyUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=80)
    enabled: Optional[bool] = None
    rpm_limit: Optional[int] = Field(default=None, ge=0, le=100000)
    allowed_models: Optional[List[str]] = None


def openai_error_body(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }
