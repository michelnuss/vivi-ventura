"""End-to-end chapter-to-audio pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .azure_tts_client import create_speech_config, synthesize_ssml_to_audio_file
from .chapter_loader import load_chapters
from .config import load_azure_tts_config_from_env
from .ssml_builder import build_chapter_ssml


@dataclass(frozen=True)
class ChapterFailure:
    chapter_index: int
    chapter_title: str
    reason: str


@dataclass
class AudiobookGenerationReport:
    output_dir: Path
    generated_files: List[Path] = field(default_factory=list)
    skipped_empty: List[Tuple[int, str]] = field(default_factory=list)
    failures: List[ChapterFailure] = field(default_factory=list)
    audio_extension: str = "mp3"


def _chapter_filename(chapter_index: int, extension: str) -> str:
    return f"chapter_{chapter_index:02d}.{extension}"


def synthesize_chapter_audio(
    chapter_text: str,
    chapter_label: str,
    selected_voice: str,
    speech_config: object,
    output_file: Path,
    rate: str,
    paragraph_pause_ms: int,
) -> Tuple[bool, Optional[str]]:
    ssml = build_chapter_ssml(
        chapter_text=chapter_text,
        voice_name=selected_voice,
        rate=rate,
        paragraph_pause_ms=paragraph_pause_ms,
    )
    result = synthesize_ssml_to_audio_file(
        speech_config=speech_config,
        ssml=ssml,
        output_path=output_file,
    )
    if result.success:
        return True, None
    return False, f"{chapter_label}: {result.error or 'Unknown synthesis error'}"


def chapter_text_to_audio_file(
    chapter_text: str,
    chapter_title_or_number: str,
    selected_voice: str,
    output_dir: Path,
    chapter_number: int = 1,
    rate: str = "-8%",
    paragraph_pause_ms: int = 600,
    prefer_mp3: bool = True,
) -> Path:
    if not chapter_text.strip():
        raise ValueError(f"Chapter is empty and cannot be synthesized: {chapter_title_or_number}")

    config = load_azure_tts_config_from_env(
        voice_override=selected_voice,
        rate=rate,
        paragraph_pause_ms=paragraph_pause_ms,
        prefer_mp3=prefer_mp3,
    )
    speech_config, extension = create_speech_config(config)
    output_file = output_dir / _chapter_filename(max(1, chapter_number), extension)

    success, error = synthesize_chapter_audio(
        chapter_text=chapter_text,
        chapter_label=chapter_title_or_number,
        selected_voice=config.voice,
        speech_config=speech_config,
        output_file=output_file,
        rate=config.rate,
        paragraph_pause_ms=config.paragraph_pause_ms,
    )
    if not success:
        raise RuntimeError(error or f"Failed to synthesize chapter: {chapter_title_or_number}")
    return output_file


def generate_audiobook_for_book(
    chapters_dir: Path,
    output_dir: Path,
    voice_override: Optional[str] = None,
    rate: str = "-8%",
    paragraph_pause_ms: int = 600,
    limit: Optional[int] = None,
    prefer_mp3: bool = True,
) -> AudiobookGenerationReport:
    config = load_azure_tts_config_from_env(
        voice_override=voice_override,
        rate=rate,
        paragraph_pause_ms=paragraph_pause_ms,
        prefer_mp3=prefer_mp3,
    )
    speech_config, extension = create_speech_config(config)

    chapters = load_chapters(chapters_dir)
    if limit is not None:
        chapters = chapters[: max(0, limit)]

    output_dir.mkdir(parents=True, exist_ok=True)
    report = AudiobookGenerationReport(output_dir=output_dir, audio_extension=extension)

    if not chapters:
        print(f"No chapters found for audiobook generation in {chapters_dir}")
        return report

    print(
        f"Generating audiobook with voice '{config.voice}' "
        f"for {len(chapters)} chapter(s) into: {output_dir}"
    )

    for chapter in chapters:
        chapter_label = chapter.title or f"Chapter {chapter.index:02d}"
        chapter_text = chapter.text.strip()
        if not chapter_text:
            report.skipped_empty.append((chapter.index, chapter_label))
            print(f"Skipping empty chapter {chapter.index:02d}: {chapter_label}")
            continue

        output_file = output_dir / _chapter_filename(chapter.index, extension)
        success, error = synthesize_chapter_audio(
            chapter_text=chapter_text,
            chapter_label=chapter_label,
            selected_voice=config.voice,
            speech_config=speech_config,
            output_file=output_file,
            rate=config.rate,
            paragraph_pause_ms=config.paragraph_pause_ms,
        )
        if success:
            report.generated_files.append(output_file)
            print(f"Wrote audio: {output_file}")
            continue

        report.failures.append(
            ChapterFailure(
                chapter_index=chapter.index,
                chapter_title=chapter_label,
                reason=error or "Unknown synthesis error",
            )
        )
        print(f"ERROR chapter {chapter.index:02d} ({chapter_label}): {error}")

    return report
