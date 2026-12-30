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
    logprobs: Optional[bool] = None
    top_logprobs: Optional[int] = None
    functions: Optional[List[Dict[str, Any]]] = None
    function_call: Optional[Any] = None


class TextCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    prompt: Union[str, List[str]]
    suffix: Optional[str] = None
    max_tokens: Optional[int] = 256
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = 1
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    echo: Optional[bool] = False
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    seed: Optional[int] = None
    user: Optional[str] = None


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "auto"
    input: Union[str, List[Dict[str, Any]]]
    instructions: Optional[str] = None
    previous_response_id: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    text: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    stream: Optional[bool] = False
    reasoning: Optional[Dict[str, Any]] = None
    store: Optional[bool] = True
    metadata: Optional[Dict[str, Any]] = None
    user: Optional[str] = None
    prompt_cache_key: Optional[str] = None


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "tts-1"
    input: str = Field(..., min_length=1, max_length=16000)
    voice: str = "alloy"
    response_format: Literal["mp3", "opus", "aac", "flac", "wav", "pcm"] = "mp3"
    speed: Optional[float] = 1.0
    instructions: Optional[str] = None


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
    fallback_unknown_model_to_auto: Optional[bool] = None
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
