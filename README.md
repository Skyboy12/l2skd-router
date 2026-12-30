# L2SKD OpenAI-Compatible Gemini Router (v0.3.1)

Self-hosted OpenAI-compatible API gateway that aggregates **Google AI Studio Free-tier** high-quota models across three coordinated pools, with **round-robin load balancing**, **session-authenticated Operations Console**, **per-app client keys**, **24h metrics**, and **Prometheus `/metrics`**.

1. **REST Pool**
   - **`fast` (Gemma 4 Pool):** `gemma-4-31b-it` + `gemma-4-26b-a4b-it` — **28.8K RPD** combined (soft-capped at **14K TPM/model** to avoid `429`). Automatically folds `system` messages into the first `user` message.
   - **`balanced` (Flash Lite Pool):** `gemini-3.5-flash-lite` + `gemini-3.1-flash-lite` — **1K RPD**, **250K TPM/model**, 1M context, `tools`, JSON schema, multimodal vision, thinking.
   - **`smart` (20-RPD Pool):** `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3-flash`, `gemini-helium`, `gemini-2.5-flash-lite`.
   - **Embeddings:** `gemini-embedding-2` and `gemini-embedding-001` (strictly **no** cross-space fallback).
   - **Audio STT:** `gemini-transcribe-1` → `gemini-3.5-flash-lite` → `gemini-transcribe-live-1` (Unlimited RPD via WS).
2. **Smart Routing (`model="auto"`)**
   - Fast deterministic rules (`tools` / JSON schema / vision / `>7.5K` tokens → `balanced`, tiny greetings → `fast`).
   - Semantic routing via **Gemini Decisions API** (`models/gemini-decision-2` → `models/gemini-decision-1`, **20K RPD / 400 RPM**, 0 output tokens) with 5-minute TTL cache & heuristic fallback.
   - SQLite WAL-mode **RPM/TPM (60s sliding) + RPD (`America/Los_Angeles` midnight reset)** scheduler with per-`(key, model)` cooldowns and multi-key rotation.
3. **Live API WebSocket Bridge (`model="unlimited-live"` / fallback)**
   - Translates OpenAI HTTP/SSE `/v1/chat/completions` → `BidiGenerateContent` (`v1beta` WebSocket) across:
     - `gemini-4-live` (Unlimited RPM/RPD, 65K TPM)
     - `gemini-3.8-live` (Unlimited RPM/RPD, 65K TPM)
     - `gemini-3.8-live-extended-thinking` (Unlimited RPM/RPD, 65K TPM, `thinking_level="MEDIUM"` UPPERCASE)
     - `gemini-3.1-flash-live-preview` (Unlimited RPM/RPD, 65K TPM)
     - `gemini-2.5-flash-native-audio-preview-12-2025` (Unlimited RPM/RPD, **1M TPM**)
   - Requests `AUDIO` + `output_audio_transcription`, discards raw PCM audio, and streams transcript deltas as OpenAI SSE `chat.completion.chunk` events.

## What's New in v0.3.1

- **Hardened Security & Auth:**
  - `GET /metrics` is now protected and accepts a valid admin session cookie, `X-Admin-Token`, `Authorization: Bearer <secret>`, or `Authorization: Basic <user:secret>` matching either `.env` `ADMIN_TOKEN` or the stored `scrypt` admin password (open only in dev mode when neither is configured).
  - CSRF protection (`Origin` / `Sec-Fetch-Site`) on cookie-authenticated state-changing `/admin/api/*` requests.
  - `CORSMiddleware` automatically disables `allow_credentials` when `CORS_ORIGINS=*`.
  - OpenAPI docs (`/docs`, `/redoc`, `/openapi.json`) are disabled by default (`ENABLE_DOCS=false`).
  - Streaming audio upload cap (`MAX_AUDIO_UPLOAD_MB=25`, returns `413` when exceeded).
  - Optional zero-dependency at-rest API key encryption (`ENCRYPTION_KEY`, `enc:v1:` authenticated format) and `chmod 700`/`600` DB hardening in `deploy/install_lxc.sh`.
- **Reliability & Persistence:**
  - `RestAdapter.open_stream()` now mirrors `create_completion()` by stripping `presence_penalty`/`frequency_penalty` and retrying once on HTTP 400 `"penalty is not enabled"`.
  - `/v1/responses` streaming now emits full `function_call` item lifecycle events (`response.output_item.added`, `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.output_item.done`) and includes tool calls in `response.completed`.
  - Persistent `live_sessions` SQLite table so 2-hour Live API `resumption_handle` values survive router restarts.
  - Periodic SQLite pruning (`quota_events`, `request_logs`, `audit_logs`) instead of pruning on every write.
- **Docker & CI:** Added `Dockerfile`, `docker-compose.yml`, `.dockerignore`, and `.github/workflows/ci.yml`.

## What's New in v0.3.0

- **Complete OpenAI-Compatible Endpoint Suite:**
  - `POST /v1/responses`, `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}` (OpenAI Responses API with `previous_response_id` state, `tools`, `instructions`, and SSE `response.output_text.delta` / `response.completed` events).
  - `POST /v1/completions` (Legacy Completions + FIM `suffix` autocomplete + `echo` + SSE streaming).
  - `POST /v1/audio/speech` (OpenAI TTS mapped to Gemini 3.8 Flash-Lite/Flash TTS with OpenAI voice mapping, WAV/PCM/FFmpeg mp3, and 1h response cache).
- **Full Chat & Client Parity:** Forwards `presence_penalty`, `frequency_penalty`, `logprobs`, `top_logprobs`, `parallel_tool_calls`; converts legacy `functions`/`function_call` to `tools`/`tool_choice`; passes `temperature`/`top_p`/`max_output_tokens`/`stop` to `LiveWsAdapter`; suppresses synthetic usage-only `choices: []` SSE chunks when client omits `include_usage`.
- **Disconnect Cancellation & Alias Coverage:** Cancels non-stream upstream calls promptly on client disconnect; adds `text-embedding-ada-002`, `tts-1`, `tts-1-hd`, `gpt-4.1-mini/nano`, `o1`/`o4-mini`, dated OpenAI prefixes, and optional `FALLBACK_UNKNOWN_MODEL_TO_AUTO`.

## What's New in v0.2.2

- **Stateful Live API WS Pool + Resumption + Compression (`ENABLE_LIVE_SESSION_POOL=true`):** Keeps active `BidiGenerateContent` WebSockets warm (`120s` idle TTL), diffs OpenAI `messages[]` to send **delta-only** turns, preserves server **Session Resumption** handles (`2h` valid, survives ~10m WS resets & `GoAway`), and enables sliding-window **Context Window Compression**. Reports `X-Router-Live-Session` (`ws_warm`, `ws_resumed`, `ws_fresh`).
- **Deterministic Response Cache (`ENABLE_RESPONSE_CACHE=true`):** In-memory LRU+TTL cache for `/v1/embeddings` (`1h` TTL), `/v1/decisions` (`2m` TTL), and opt-in `temperature=0` non-streaming chat. Reports `X-Router-Response-Cache` (`hit`/`miss`/`bypass`).
- **REST Caching Polish:** Canonicalizes `system` messages at the front for Gemini implicit cache hits and auto-injects `stream_options.include_usage=true` on Gemini REST streams.
- **Flush Endpoint & Metrics:** `POST /admin/api/cache/clear`, Dashboard Live Pool summary strip, and Prometheus gauges/counters for warm sessions, resumption handles, and response cache hit/miss.

## What's New in v0.2.1

- **Prefix-Sticky Cache Affinity (`ENABLE_CACHE_AFFINITY=true`):** Pins multi-turn conversations, system prompts, tool definitions, `prompt_cache_key`, and explicit `cached_content` IDs to the same healthy `(key, model)` slot (default TTL `600s`) to maximize Gemini Implicit Cache hits. Simple single-turn requests still distribute via pure Round-Robin.
- **Cache Telemetry:** Extracts `cached_tokens` from `usage.prompt_tokens_details.cached_tokens` (both non-stream & SSE streaming), tracks 24h **Cache Hit Rate (%)** in `/admin/api/metrics`, logs, CSV export, and Prometheus (`l2skd_tokens_24h{type="cached"}`, `l2skd_cache_hit_rate_24h`, `l2skd_cache_affinity_entries`).
- **`extra_body` / `cached_content` Passthrough:** Forwards Gemini-specific extensions safely through `/v1/chat/completions`.

## What's New in v0.2.0

- **Load Balancing:** `round_robin` (default), `weighted_round_robin` (Nginx SWWR), `least_loaded` (usage ratio + EMA latency), and `fill_first` — plus optional in-tier model round-robin.
- **Auth & Security:** Dedicated `/login` page, `scrypt` password hashing, `httpOnly` `l2skd_session` cookies, per-IP login rate limiting (`429` + `Retry-After`), active session management, audit logs, and strict CSP (`SecurityHeadersMiddleware`).
- **Per-App Client Keys:** Mint `sk-l2skd-...` keys (shown once) with RPM limits and model allowlists alongside `.env` `ROUTER_API_KEYS`.
- **Observability:** Real streaming SSE token usage recording, 24h hourly SVG chart, filtered logs + CSV export, bulk Gemini key import + Test All, and Prometheus `GET /metrics`.

## Public Deployment

- **OpenAI Base URL:** `https://router.example.com/v1`
- **Admin Dashboard:** `https://router.example.com/admin` (redirects to `/login`)
- **Prometheus Metrics:** `https://router.example.com/metrics`
- **Health Check:** `https://router.example.com/health`
- **Host:** Proxmox VE node `<pve-node>` → LXC container (`l2skd-router`, `192.168.1.100:8000`)
- **Tunnel:** Cloudflare Tunnel `<cloudflare-tunnel>` → `router.example.com` (proxied HTTPS)

## Client Usage

### Python (OpenAI SDK)

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://router.example.com/v1",
    api_key="YOUR_ROUTER_API_KEY",
)

resp = client.chat.completions.create(
    model="auto",  # auto | fast | balanced | smart | unlimited-live | live-thinking
    messages=[{"role": "user", "content": "Xin chào!"}],
)
print(resp.choices[0].message.content)
```

### curl (Streaming SSE)

```bash
curl -N https://router.example.com/v1/chat/completions \
  -H "Authorization: Bearer YOUR_ROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"unlimited-live","stream":true,"messages":[{"role":"user","content":"Say hello briefly."}]}'
```

## Response Transparency Headers

Every `/v1/chat/completions` response includes:
- `X-Router-Requested-Model`
- `X-Router-Selected-Model`
- `X-Router-Tier`
- `X-Router-Transport` (`rest` or `live-ws`)
- `X-Router-Classifier` (`rule`, `decision-api`, `cache`, `heuristic`, `explicit`)
- `X-Router-Attempts`
- `X-Router-Strategy`
- `X-Router-Key`
- `X-Router-Cache-Affinity` (`hit`, `miss`, or `off`)
- `X-Router-Live-Session` (`ws_warm`, `ws_resumed`, or `ws_fresh` for `live-ws`)
- `X-Router-Response-Cache` (`hit`, `miss`, or `bypass`)

## Local Development & Tests

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt pytest pytest-asyncio
.venv\Scripts\pytest -v
```

## Docker Deployment

```bash
cp .env.example .env
# Edit .env with your ROUTER_API_KEYS, ADMIN_TOKEN, and GEMINI_API_KEYS
docker compose up -d --build
```
