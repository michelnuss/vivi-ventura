"""Audiobook generation package powered by Azure Speech Text-to-Speech."""

from .pipeline import (
    AudiobookGenerationReport,
    chapter_text_to_audio_file,
    generate_audiobook_for_book,
)

__all__ = [
    "AudiobookGenerationReport",
    "chapter_text_to_audio_file",
    "generate_audiobook_for_book",
]
