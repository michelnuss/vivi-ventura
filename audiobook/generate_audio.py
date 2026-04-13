#!/usr/bin/env python3
"""Generate chapter audio from a chapters directory."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import generate_audiobook_for_book


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate audiobook chapter audio using Azure Speech TTS."
    )
    parser.add_argument(
        "--chapters-dir",
        required=True,
        help="Directory containing chapters.json and chapter text files",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output directory for chapter audio (default: <chapters-dir>/../output_audio)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Override AZURE_TTS_VOICE (e.g., en-US-JennyNeural)",
    )
    parser.add_argument(
        "--rate",
        default="-8%",
        help='SSML prosody rate (default: "-8%%")',
    )
    parser.add_argument(
        "--paragraph-pause-ms",
        type=int,
        default=600,
        help="Pause between paragraphs in milliseconds (default: 600)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional chapter limit for test runs",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    chapters_dir = Path(args.chapters_dir).expanduser().resolve()
    output_dir = (
        Path(args.output).expanduser().resolve()
        if args.output
        else chapters_dir.parent / "output_audio"
    )

    try:
        report = generate_audiobook_for_book(
            chapters_dir=chapters_dir,
            output_dir=output_dir,
            voice_override=args.voice,
            rate=args.rate,
            paragraph_pause_ms=args.paragraph_pause_ms,
            limit=args.limit,
            prefer_mp3=True,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(f"Audiobook generation failed: {exc}") from exc

    print(f"Audiobook output folder: {report.output_dir}")
    print(f"Generated chapter audio files: {len(report.generated_files)}")
    if report.skipped_empty:
        print(f"Skipped empty chapters: {len(report.skipped_empty)}")
    if report.failures:
        print(f"Chapters with synthesis errors: {len(report.failures)}")


if __name__ == "__main__":
    main()
