"""Configuration helpers for Azure Speech TTS."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

DEFAULT_AZURE_TTS_VOICE = "en-US-JennyNeural"
DEFAULT_NARRATION_RATE = "-8%"
DEFAULT_PARAGRAPH_PAUSE_MS = 600


@dataclass(frozen=True)
class AzureTTSConfig:
    speech_key: str
    speech_region: str
    voice: str
    rate: str
    paragraph_pause_ms: int
    prefer_mp3: bool = True


def load_azure_tts_config_from_env(
    voice_override: Optional[str] = None,
    rate: str = DEFAULT_NARRATION_RATE,
    paragraph_pause_ms: int = DEFAULT_PARAGRAPH_PAUSE_MS,
    prefer_mp3: bool = True,
) -> AzureTTSConfig:
    speech_key = (os.getenv("AZURE_SPEECH_KEY") or "").strip()
    speech_region = (os.getenv("AZURE_SPEECH_REGION") or "").strip()
    env_voice = (os.getenv("AZURE_TTS_VOICE") or "").strip()
    selected_voice = (voice_override or env_voice or DEFAULT_AZURE_TTS_VOICE).strip()

    missing = []
    if not speech_key:
        missing.append("AZURE_SPEECH_KEY")
    if not speech_region:
        missing.append("AZURE_SPEECH_REGION")
    if missing:
        raise ValueError(
            "Missing required environment variables for audiobook generation: "
            + ", ".join(missing)
        )
    if paragraph_pause_ms < 0:
        raise ValueError("Paragraph pause must be >= 0 milliseconds.")
    if not selected_voice:
        raise ValueError("AZURE_TTS_VOICE is empty. Provide a valid Azure neural voice name.")

    return AzureTTSConfig(
        speech_key=speech_key,
        speech_region=speech_region,
        voice=selected_voice,
        rate=rate,
        paragraph_pause_ms=paragraph_pause_ms,
        prefer_mp3=prefer_mp3,
    )
