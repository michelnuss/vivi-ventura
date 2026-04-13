"""Azure Speech SDK helpers for Text-to-Speech synthesis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from .config import AzureTTSConfig

try:
    import azure.cognitiveservices.speech as speechsdk
except Exception:  # noqa: BLE001
    speechsdk = None


@dataclass(frozen=True)
class SynthesisResult:
    success: bool
    error: Optional[str] = None


def _resolve_output_format(prefer_mp3: bool) -> Tuple[Optional[object], str]:
    if speechsdk is None:
        raise RuntimeError(
            "Azure Speech SDK is not installed. Install with: "
            "pip install azure-cognitiveservices-speech"
        )

    format_enum = speechsdk.SpeechSynthesisOutputFormat
    if prefer_mp3:
        mp3_formats = (
            "Audio48Khz192KBitRateMonoMp3",
            "Audio24Khz160KBitRateMonoMp3",
            "Audio24Khz96KBitRateMonoMp3",
            "Audio16Khz64KBitRateMonoMp3",
        )
        for format_name in mp3_formats:
            if hasattr(format_enum, format_name):
                return getattr(format_enum, format_name), "mp3"

    wav_formats = ("Riff24Khz16BitMonoPcm", "Riff16Khz16BitMonoPcm")
    for format_name in wav_formats:
        if hasattr(format_enum, format_name):
            return getattr(format_enum, format_name), "wav"

    return None, "wav"


def create_speech_config(config: AzureTTSConfig) -> Tuple[object, str]:
    if speechsdk is None:
        raise RuntimeError(
            "Azure Speech SDK is not installed. Install with: "
            "pip install azure-cognitiveservices-speech"
        )

    speech_config = speechsdk.SpeechConfig(
        subscription=config.speech_key,
        region=config.speech_region,
    )
    speech_config.speech_synthesis_voice_name = config.voice

    output_format, extension = _resolve_output_format(config.prefer_mp3)
    if output_format is not None:
        speech_config.set_speech_synthesis_output_format(output_format)

    return speech_config, extension


def synthesize_ssml_to_audio_file(
    speech_config: object,
    ssml: str,
    output_path: Path,
) -> SynthesisResult:
    if speechsdk is None:
        return SynthesisResult(
            success=False,
            error=(
                "Azure Speech SDK is not installed. Install with: "
                "pip install azure-cognitiveservices-speech"
            ),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        audio_config = speechsdk.audio.AudioOutputConfig(filename=str(output_path))
        synthesizer = speechsdk.SpeechSynthesizer(
            speech_config=speech_config,
            audio_config=audio_config,
        )
        result = synthesizer.speak_ssml_async(ssml).get()
    except Exception as exc:  # noqa: BLE001
        return SynthesisResult(success=False, error=f"{type(exc).__name__}: {exc}")

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return SynthesisResult(success=True)

    if result.reason == speechsdk.ResultReason.Canceled:
        details = speechsdk.CancellationDetails.from_result(result)
        reason = f"{details.reason}"
        if details.error_details:
            reason = f"{reason}: {details.error_details}"
        return SynthesisResult(success=False, error=reason)

    return SynthesisResult(success=False, error=f"Unexpected synthesis result: {result.reason}")
