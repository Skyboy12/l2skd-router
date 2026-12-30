"""Configuration, model catalog, and routing policies for L2SKD Router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

TransportType = Literal["rest", "live-ws", "embeddings", "audio", "decisions"]
TierName = Literal["fast", "balanced", "smart", "unlimited-live", "decisions", "embeddings", "audio", "tts"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    tier: TierName
    transport: TransportType
    rpm: Optional[int]  # None = Unlimited
    tpm: Optional[int]  # None = Unlimited
    rpd: Optional[int]  # None = Unlimited
    rpm_soft: Optional[int] = None
    tpm_soft: Optional[int] = None
    rpd_soft: Optional[int] = None
    supports_tools: bool = False
    supports_json_schema: bool = False
    supports_vision: bool = False
    supports_system_role: bool = True
    supports_thinking: bool = False
    live_supports_thinking: bool = False
    live_default_thinking_level: Optional[str] = None
    live_supports_history_config: bool = False
    live_supports_session_resumption: bool = True
    owned_by: str = "google"
    notes: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    def effective_rpm_limit(self) -> Optional[int]:
        if self.rpm is None:
            return None
        return self.rpm_soft if self.rpm_soft is not None else self.rpm

    def effective_tpm_limit(self) -> Optional[int]:
        if self.tpm is None:
            return None
        return self.tpm_soft if self.tpm_soft is not None else self.tpm

    def effective_rpd_limit(self) -> Optional[int]:
        if self.rpd is None:
            return None
        return self.rpd_soft if self.rpd_soft is not None else self.rpd


# Observed Google AI Studio Free-tier limits (2026-12-28)
MODEL_CATALOG: Dict[str, ModelSpec] = {
    # --- Tier: fast (REST Pool — High RPD, Tight TPM) ---
    "gemma-4-31b-it": ModelSpec(
        id="gemma-4-31b-it",
        display_name="Gemma 4 31B",
        tier="fast",
        transport="rest",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        rpm_soft=28,
        tpm_soft=14_000,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=False,  # Safe default: fold system into user prompt for Gemma
        notes="High RPD workhorse; soft-capped at 14K TPM to prevent 429.",
    ),
    "gemma-4-26b-a4b-it": ModelSpec(
        id="gemma-4-26b-a4b-it",
        display_name="Gemma 4 26B MoE",
        tier="fast",
        transport="rest",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        rpm_soft=28,
        tpm_soft=14_000,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=False,
        notes="MoE fast workhorse; paired with 31B -> 28.8K RPD.",
    ),
    # --- Tier: balanced (REST Pool — High TPM, Full Tools/JSON/Vision/1M) ---
    "gemini-3.5-flash-lite": ModelSpec(
        id="gemini-3.5-flash-lite",
        display_name="Gemini 3.5 Flash Lite",
        tier="balanced",
        transport="rest",
        rpm=15,
        tpm=250_000,
        rpd=500,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
        notes="Primary high-TPM multimodal & tool-calling model.",
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        id="gemini-3.1-flash-lite",
        display_name="Gemini 3.1 Flash Lite",
        tier="balanced",
        transport="rest",
        rpm=15,
        tpm=250_000,
        rpd=500,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
        notes="Paired with 3.5 Flash Lite -> 1K RPD, 500K TPM.",
    ),
    # --- Tier: smart (REST Pool — 20 RPD High-Intelligence Pool) ---
    "gemini-4-hydrogen": ModelSpec(
        id="gemini-4-hydrogen",
        display_name="Gemini 4 Hydrogen",
        tier="smart",
        transport="rest",
        rpm=5,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
    ),
    "gemini-3.8-flash": ModelSpec(
        id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        tier="smart",
        transport="rest",
        rpm=5,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
    ),
    "gemini-3.6-flash": ModelSpec(
        id="gemini-3.6-flash",
        display_name="Gemini 3.6 Flash",
        tier="smart",
        transport="rest",
        rpm=5,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
    ),
    "gemini-3-flash": ModelSpec(
        id="gemini-3-flash",
        display_name="Gemini 3 Flash",
        tier="smart",
        transport="rest",
        rpm=5,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
    ),
    "gemini-helium": ModelSpec(
        id="gemini-helium",
        display_name="Gemini Helium",
        tier="smart",
        transport="rest",
        rpm=5,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
        supports_thinking=True,
    ),
    "gemini-2.5-flash-lite": ModelSpec(
        id="gemini-2.5-flash-lite",
        display_name="Gemini 2.5 Flash Lite",
        tier="smart",
        transport="rest",
        rpm=10,
        tpm=250_000,
        rpd=20,
        supports_tools=True,
        supports_json_schema=True,
        supports_vision=True,
        supports_system_role=True,
    ),
    # --- Tier: unlimited-live (Live API WS Bridge — Unlimited RPM/RPD) ---
    "gemini-4-live": ModelSpec(
        id="gemini-4-live",
        display_name="Gemini 4 Live (WS Bridge)",
        tier="unlimited-live",
        transport="live-ws",
        rpm=None,
        tpm=65_000,
        rpd=None,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=True,
        live_supports_thinking=True,
        live_default_thinking_level="LOW",
        live_supports_history_config=True,
        notes="Unlimited RPM/RPD via BidiGenerateContent + output_audio_transcription (plain text only).",
    ),
    "gemini-3.8-live": ModelSpec(
        id="gemini-3.8-live",
        display_name="Gemini 3.8 Live (WS Bridge)",
        tier="unlimited-live",
        transport="live-ws",
        rpm=None,
        tpm=65_000,
        rpd=None,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=True,
        live_supports_thinking=False,  # Must omit thinking_level on gemini-3.8-live!
        live_supports_history_config=True,
    ),
    "gemini-3.8-live-extended-thinking": ModelSpec(
        id="gemini-3.8-live-extended-thinking",
        display_name="Gemini 3.8 Live Extended Thinking (WS Bridge)",
        tier="unlimited-live",
        transport="live-ws",
        rpm=None,
        tpm=65_000,
        rpd=None,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=True,
        supports_thinking=True,
        live_supports_thinking=True,
        live_default_thinking_level="MEDIUM",
        live_supports_history_config=True,
    ),
    "gemini-3.1-flash-live-preview": ModelSpec(
        id="gemini-3.1-flash-live-preview",
        display_name="Gemini 3.1 Flash Live Preview (WS Bridge)",
        tier="unlimited-live",
        transport="live-ws",
        rpm=None,
        tpm=65_000,
        rpd=None,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=True,
        live_supports_thinking=True,
        live_default_thinking_level="MINIMAL",
        live_supports_history_config=True,
    ),
    "gemini-2.5-flash-native-audio-preview-12-2025": ModelSpec(
        id="gemini-2.5-flash-native-audio-preview-12-2025",
        display_name="Gemini 2.5 Flash Native Audio (WS Bridge, 1M TPM)",
        tier="unlimited-live",
        transport="live-ws",
        rpm=None,
        tpm=1_000_000,
        rpd=None,
        supports_tools=False,
        supports_json_schema=False,
        supports_vision=False,
        supports_system_role=True,
        live_supports_thinking=False,
        live_supports_history_config=False,
        notes="Highest TPM (1M) Unlimited Live API model (plain text only).",
    ),
    # --- Decisions API Pool ---
    "gemini-decision-2": ModelSpec(
        id="gemini-decision-2",
        display_name="Gemini Decision 2",
        tier="decisions",
        transport="decisions",
        rpm=200,
        tpm=50_000,
        rpd=10_000,
    ),
    "gemini-decision-1": ModelSpec(
        id="gemini-decision-1",
        display_name="Gemini Decision 1",
        tier="decisions",
        transport="decisions",
        rpm=200,
        tpm=50_000,
        rpd=10_000,
    ),
    # --- Embeddings Pool (NEVER cross-fallback!) ---
    "gemini-embedding-2": ModelSpec(
        id="gemini-embedding-2",
        display_name="Gemini Embedding 2",
        tier="embeddings",
        transport="embeddings",
        rpm=100,
        tpm=30_000,
        rpd=1_000,
        notes="Multimodal embedding space (incompatible with 001).",
    ),
    "gemini-embedding-001": ModelSpec(
        id="gemini-embedding-001",
        display_name="Gemini Embedding 001",
        tier="embeddings",
        transport="embeddings",
        rpm=100,
        tpm=30_000,
        rpd=1_000,
        notes="Text-only embedding space (incompatible with 2).",
    ),
    # --- Audio STT Pool ---
    "gemini-transcribe-1": ModelSpec(
        id="gemini-transcribe-1",
        display_name="Gemini Transcribe 1",
        tier="audio",
        transport="audio",
        rpm=30,
        tpm=100_000,
        rpd=300,
    ),
    "gemini-transcribe-live-1": ModelSpec(
        id="gemini-transcribe-live-1",
        display_name="Gemini Transcribe Live 1",
        tier="audio",
        transport="live-ws",
        rpm=None,
        tpm=50_000,
        rpd=None,
    ),
    # --- Audio TTS Pool ---
    "gemini-3.8-flash-lite-tts": ModelSpec(
        id="gemini-3.8-flash-lite-tts",
        display_name="Gemini 3.8 Flash-Lite TTS",
        tier="tts",
        transport="audio",
        rpm=15,
        tpm=100_000,
        rpd=200,
        notes="Fast low-latency TTS via Interactions API (WAV/PCM/FFmpeg mp3).",
    ),
    "gemini-3.8-flash-tts": ModelSpec(
        id="gemini-3.8-flash-tts",
        display_name="Gemini 3.8 Flash TTS",
        tier="tts",
        transport="audio",
        rpm=10,
        tpm=100_000,
        rpd=100,
        notes="High-fidelity expressive TTS via Interactions API.",
    ),
}

# Ordered model pools per tier
TIER_POOLS: Dict[str, List[str]] = {
    "fast": [
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
    ],
    "balanced": [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    ],
    "smart": [
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3-flash",
        "gemini-helium",
        "gemini-2.5-flash-lite",
    ],
    "unlimited-live": [
        "gemini-4-live",
        "gemini-3.8-live",
        "gemini-3.8-live-extended-thinking",
        "gemini-3.1-flash-live-preview",
        "gemini-2.5-flash-native-audio-preview-12-2025",
    ],
    "decisions": [
        "gemini-decision-2",
        "gemini-decision-1",
    ],
    "embeddings": [
        "gemini-embedding-2",
        "gemini-embedding-001",
    ],
    "audio": [
        "gemini-transcribe-1",
        "gemini-transcribe-live-1",
    ],
    "tts": [
        "gemini-3.8-flash-lite-tts",
        "gemini-3.8-flash-tts",
    ],
}

# Virtual models exposed in GET /v1/models
VIRTUAL_MODELS: Dict[str, Dict[str, str]] = {
    "auto": {
        "owned_by": "l2skd-router",
        "description": "Hybrid Smart Router (deterministic guards + Decisions API + quota failover).",
    },
    "fast": {
        "owned_by": "l2skd-router",
        "description": "Prioritizes unlimited-live (plain text) -> Gemma 4 -> balanced -> smart. Skips live for vision/tools/JSON.",
    },
    "fast-high-quota": {
        "owned_by": "l2skd-router",
        "description": "Alias for fast (Gemma 4 pool).",
    },
    "balanced": {
        "owned_by": "l2skd-router",
        "description": "Gemini 3.5/3.1 Flash Lite pool (1K RPD, 250K TPM, tools/JSON/vision) -> smart -> fast -> live.",
    },
    "balanced-tools": {
        "owned_by": "l2skd-router",
        "description": "Alias for balanced (Flash Lite pool).",
    },
    "smart": {
        "owned_by": "l2skd-router",
        "description": "High-intelligence 20-RPD pool (Gemini 4 Hydrogen, 3.8/3.6/3 Flash, Helium) -> balanced -> live.",
    },
    "smart-fallback": {
        "owned_by": "l2skd-router",
        "description": "Alias for smart.",
    },
    "unlimited-live": {
        "owned_by": "l2skd-router",
        "description": "Live API WebSocket Bridge pool (Unlimited RPM/RPD via BidiGenerateContent).",
    },
    "live-thinking": {
        "owned_by": "l2skd-router",
        "description": "Live API WS Bridge prioritizing gemini-3.8-live-extended-thinking.",
    },
}

# Common OpenAI / virtual aliases mapped to tier chains
MODEL_ALIASES: Dict[str, List[str]] = {
    "fast": ["unlimited-live", "fast", "balanced", "smart"],
    "fast-high-quota": ["unlimited-live", "fast", "balanced", "smart"],
    "gpt-4o-mini": ["unlimited-live", "fast", "balanced", "smart"],
    "gpt-4o-mini-2024-07-18": ["unlimited-live", "fast", "balanced", "smart"],
    "gpt-3.5-turbo": ["unlimited-live", "fast", "balanced", "smart"],
    "balanced": ["balanced", "smart", "fast", "unlimited-live"],
    "balanced-tools": ["balanced", "smart", "fast", "unlimited-live"],
    "gpt-4o": ["balanced", "smart", "fast", "unlimited-live"],
    "gpt-4.1": ["balanced", "smart", "unlimited-live"],
    "gpt-4.1-mini": ["balanced", "smart", "fast", "unlimited-live"],
    "gpt-4.1-nano": ["unlimited-live", "fast", "balanced", "smart"],
    "gpt-4-turbo": ["balanced", "smart", "unlimited-live"],
    "gpt-4": ["balanced", "smart", "unlimited-live"],
    "smart": ["smart", "balanced", "unlimited-live"],
    "smart-fallback": ["smart", "balanced", "unlimited-live"],
    "o1": ["smart", "balanced", "unlimited-live"],
    "o1-mini": ["smart", "balanced", "unlimited-live"],
    "o3": ["smart", "balanced", "unlimited-live"],
    "o3-mini": ["smart", "balanced", "unlimited-live"],
    "o4-mini": ["smart", "balanced", "unlimited-live"],
    "gpt-5": ["smart", "balanced", "unlimited-live"],
    "unlimited-live": ["unlimited-live"],
    "live": ["unlimited-live"],
    "whisper-1": ["audio"],
    "tts-1": ["tts"],
    "tts-1-hd": ["tts"],
    "gpt-4o-mini-tts": ["tts"],
    "text-embedding-ada-002": ["gemini-embedding-2"],
    "text-embedding-3-small": ["gemini-embedding-2"],
    "text-embedding-3-large": ["gemini-embedding-2"],
}


def parse_csv_env(value: str) -> List[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    db_path: str = Field(default="./data/router.db", alias="DB_PATH")

    router_api_keys_raw: str = Field(default="", alias="ROUTER_API_KEYS")
    admin_username: str = Field(default="admin", alias="ADMIN_USERNAME")
    admin_token: str = Field(default="", alias="ADMIN_TOKEN")
    session_ttl_hours: int = Field(default=24, alias="SESSION_TTL_HOURS")
    login_rate_limit_max: int = Field(default=10, alias="LOGIN_RATE_LIMIT_MAX")
    login_rate_limit_window_s: int = Field(default=900, alias="LOGIN_RATE_LIMIT_WINDOW_S")

    gemini_api_keys_raw: str = Field(default="", alias="GEMINI_API_KEYS")
    gemini_api_key_single: str = Field(default="", alias="GEMINI_API_KEY")

    lb_strategy: str = Field(default="round_robin", alias="LB_STRATEGY")
    enable_model_round_robin: bool = Field(default=True, alias="ENABLE_MODEL_ROUND_ROBIN")
    enable_cache_affinity: bool = Field(default=True, alias="ENABLE_CACHE_AFFINITY")
    cache_affinity_ttl_seconds: int = Field(default=600, alias="CACHE_AFFINITY_TTL_SECONDS")
    enable_live_session_pool: bool = Field(default=True, alias="ENABLE_LIVE_SESSION_POOL")
    live_session_idle_ttl_seconds: int = Field(default=120, alias="LIVE_SESSION_IDLE_TTL_SECONDS")
    live_resumption_ttl_seconds: int = Field(default=5400, alias="LIVE_RESUMPTION_TTL_SECONDS")
    live_pool_max_sessions: int = Field(default=8, alias="LIVE_POOL_MAX_SESSIONS")
    enable_response_cache: bool = Field(default=True, alias="ENABLE_RESPONSE_CACHE")
    enable_chat_response_cache: bool = Field(default=False, alias="ENABLE_CHAT_RESPONSE_CACHE")
    fallback_unknown_model_to_auto: bool = Field(
        default=False, alias="FALLBACK_UNKNOWN_MODEL_TO_AUTO"
    )
    prefer_live_for_plain_text: bool = Field(default=True, alias="PREFER_LIVE_FOR_PLAIN_TEXT")
    enable_decision_classifier: bool = Field(default=True, alias="ENABLE_DECISION_CLASSIFIER")
    enable_live_fallback: bool = Field(default=True, alias="ENABLE_LIVE_FALLBACK")
    live_ws_timeout_seconds: float = Field(default=90.0, alias="LIVE_WS_TIMEOUT_SECONDS")
    decision_timeout_seconds: float = Field(default=2.5, alias="DECISION_TIMEOUT_SECONDS")
    rest_timeout_seconds: float = Field(default=120.0, alias="REST_TIMEOUT_SECONDS")
    cors_origins_raw: str = Field(default="*", alias="CORS_ORIGINS")
    enable_docs: bool = Field(default=False, alias="ENABLE_DOCS")
    max_audio_upload_mb: int = Field(default=25, alias="MAX_AUDIO_UPLOAD_MB")
    encryption_key: str = Field(default="", alias="ENCRYPTION_KEY")

    @property
    def router_api_keys(self) -> List[str]:
        return parse_csv_env(self.router_api_keys_raw)

    @property
    def gemini_api_keys(self) -> List[str]:
        keys = parse_csv_env(self.gemini_api_keys_raw)
        single = self.gemini_api_key_single.strip()
        if single and single not in keys:
            keys.insert(0, single)
        return keys

    @property
    def cors_origins(self) -> List[str]:
        origins = parse_csv_env(self.cors_origins_raw)
        return origins or ["*"]


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_V1BETA_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
