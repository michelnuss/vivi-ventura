"""SSML generation for long-form narration."""

from __future__ import annotations

import re
from typing import List, Optional
from xml.sax.saxutils import escape

DEFAULT_XML_LANG = "en-US"


def _split_paragraphs(text: str) -> List[str]:
    raw_parts = re.split(r"\n\s*\n+", text.strip())
    paragraphs: List[str] = []
    for part in raw_parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs


def _infer_xml_lang(voice_name: str) -> str:
    parts = voice_name.split("-")
    if len(parts) >= 2:
        return f"{parts[0]}-{parts[1]}"
    return DEFAULT_XML_LANG


def build_chapter_ssml(
    chapter_text: str,
    voice_name: str,
    rate: str,
    paragraph_pause_ms: int,
    xml_lang: Optional[str] = None,
) -> str:
    language = xml_lang or _infer_xml_lang(voice_name)
    paragraphs = _split_paragraphs(chapter_text)

    body_lines: List[str] = []
    for idx, paragraph in enumerate(paragraphs, start=1):
        body_lines.append(f"        <p>{escape(paragraph)}</p>")
        if paragraph_pause_ms > 0 and idx < len(paragraphs):
            body_lines.append(f'        <break time="{paragraph_pause_ms}ms" />')

    if not body_lines:
        body_lines.append("        <p></p>")

    body = "\n".join(body_lines)
    return (
        f'<speak version="1.0" xml:lang="{language}" '
        'xmlns="http://www.w3.org/2001/10/synthesis" '
        'xmlns:mstts="https://www.w3.org/2001/mstts">\n'
        f'  <voice name="{escape(voice_name)}">\n'
        f'    <prosody rate="{escape(rate)}">\n'
        f"{body}\n"
        "    </prosody>\n"
        "  </voice>\n"
        "</speak>"
    )
