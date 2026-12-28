from types import SimpleNamespace

import pytest

from l2skd_router.adapters.live_ws_adapter import (
    LiveWsAdapter,
    build_live_config,
    convert_messages_for_live,
)
from l2skd_router.config import MODEL_CATALOG


def test_build_live_config_thinking_casing():
    spec_think = MODEL_CATALOG["gemini-3.8-live-extended-thinking"]
    cfg = build_live_config(spec_think, "sys", has_history=False, reasoning_effort="high")
    assert cfg.thinking_config is not None
    assert str(cfg.thinking_config.thinking_level).upper().endswith("HIGH")

    # gemini-3.8-live MUST omit thinking_config
    spec_no_think = MODEL_CATALOG["gemini-3.8-live"]
    cfg2 = build_live_config(spec_no_think, "sys", has_history=False, reasoning_effort="high")
    assert cfg2.thinking_config is None


def test_convert_messages_for_live_collapses_history_when_needed():
    msgs = [
        {"role": "system", "content": "Be brief"},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
    ]
    sys_i, turns = convert_messages_for_live(msgs, use_history_config=False)
    assert "Be brief" in sys_i
    assert len(turns) == 1
    assert "Conversation history:" in turns[0]["parts"][0]["text"]


@pytest.mark.asyncio
async def test_live_ws_adapter_streams_transcript_and_ignores_audio():
    class FakeSession:
        def __init__(self):
            self.sent = None

        async def send_client_content(self, *, turns, turn_complete):
            self.sent = (turns, turn_complete)

        async def receive(self):
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    output_transcription=SimpleNamespace(text="Xin "),
                    turn_complete=False,
                    generation_complete=False,
                    interaction_status=None,
                )
            )
            yield SimpleNamespace(
                server_content=SimpleNamespace(
                    output_transcription=SimpleNamespace(text="chào!"),
                    turn_complete=True,
                    generation_complete=True,
                    interaction_status=None,
                )
            )

    class FakeCM:
        async def __aenter__(self):
            return FakeSession()

        async def __aexit__(self, *args):
            return False

    class FakeClient:
        aio = SimpleNamespace(live=SimpleNamespace(connect=lambda **kwargs: FakeCM()))

    adapter = LiveWsAdapter(client_factory=lambda _: FakeClient())
    spec = MODEL_CATALOG["gemini-3.8-live"]

    first, sse_gen = await adapter.open_stream(
        api_key="dummy",
        model_spec=spec,
        request_body={"messages": [{"role": "user", "content": "hi"}]},
        exposed_model="unlimited-live",
    )
    assert first == "Xin "
    events = [e async for e in sse_gen]
    joined = "".join(events)
    assert "Xin " in joined
    assert "chào!" in joined
    assert "data: [DONE]" in joined
