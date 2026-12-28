"""OpenAI Whisper-compatible /v1/audio/transcriptions adapter.

Supports:
- Primary REST audio transcription via Gemini (gemini-transcribe-1 or Flash Lite fallback)
- Live Unlimited fallback via gemini-transcribe-live-1 over BidiGenerateContent WS
  (converting uploaded audio to 16kHz 16-bit mono PCM via stdlib wave or ffmpeg).
"""

from __future__ import annotations

import asyncio
import io
import shutil
import subprocess
import wave
from typing import Optional

from google import genai
from google.genai import types

from .base import UpstreamError


def _wav_bytes_to_pcm16k(audio_bytes: bytes) -> Optional[bytes]:
    """Converts WAV bytes to 16kHz 16-bit mono PCM using stdlib wave if already 16k mono."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                return wf.readframes(wf.getnframes())
    except Exception:
        return None
    return None


def convert_to_pcm16k(audio_bytes: bytes, filename: str = "audio.wav") -> bytes:
    """Converts arbitrary audio bytes to 16kHz 16-bit LE mono PCM."""
    direct = _wav_bytes_to_pcm16k(audio_bytes)
    if direct is not None:
        return direct

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise UpstreamError(
            "Audio requires ffmpeg to convert to 16kHz mono PCM, but ffmpeg is not installed",
            status_code=400,
            retryable=False,
        )
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise UpstreamError(
            f"ffmpeg failed to decode {filename}: {proc.stderr.decode('utf-8', 'replace')[:300]}",
            status_code=400,
            retryable=False,
        )
    return proc.stdout


class AudioAdapter:
    def __init__(self, timeout_seconds: float = 60.0) -> None:
        self.timeout_seconds = timeout_seconds

    async def transcribe_rest(
        self,
        *,
        api_key: str,
        model_id: str,
        audio_bytes: bytes,
        content_type: str,
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        """Uses Gemini multimodal generate_content for non-live transcription."""
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        instruction = "Transcribe the spoken audio verbatim. Output only the transcript text."
        if language:
            instruction += f" Language hint: {language}."
        if prompt:
            instruction += f" Vocabulary/context hint: {prompt}."

        mime = content_type or "audio/wav"
        try:
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model_id,
                    contents=[
                        instruction,
                        types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                    ],
                ),
                timeout=self.timeout_seconds,
            )
            text = (getattr(resp, "text", None) or "").strip()
            return text
        except Exception as exc:
            raise UpstreamError(
                f"REST transcription ({model_id}) failed: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc

    async def transcribe_live_ws(
        self,
        *,
        api_key: str,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        language: Optional[str] = None,
        prompt: Optional[str] = None,
    ) -> str:
        """Streams PCM16k audio to gemini-transcribe-live-1 (Unlimited RPD)."""
        pcm = convert_to_pcm16k(audio_bytes, filename=filename)
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        vocab = [w.strip() for w in (prompt or "").split(",") if w.strip()][:50]
        tx_cfg = types.AudioTranscriptionConfig(
            mode="VERBATIM",
            custom_vocabulary=vocab if vocab else None,
        )
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.TEXT],
            input_audio_transcription=tx_cfg,
        )
        try:
            async with client.aio.live.connect(
                model="gemini-transcribe-live-1", config=config
            ) as session:
                step = 3200  # 100ms chunks of 16kHz 16-bit mono PCM
                for i in range(0, len(pcm), step):
                    await session.send_realtime_input(
                        audio=types.Blob(data=pcm[i : i + step], mime_type="audio/pcm;rate=16000")
                    )
                await session.send_realtime_input(audio_stream_end=True)

                parts = []
                async def _recv() -> None:
                    async for msg in session.receive():
                        sc = getattr(msg, "server_content", None)
                        if not sc:
                            continue
                        it = getattr(sc, "input_transcription", None)
                        if it and getattr(it, "text", None):
                            parts.append(str(it.text))
                        if getattr(sc, "generation_complete", False) or getattr(
                            sc, "turn_complete", False
                        ):
                            return

                await asyncio.wait_for(_recv(), timeout=self.timeout_seconds)
                return " ".join(parts).strip()
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(
                f"Live transcription (gemini-transcribe-live-1) failed: {exc}",
                status_code=502,
                retryable=True,
                raw_body=str(exc),
            ) from exc
