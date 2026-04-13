"""Load chapter text from JSON, Markdown, or TXT sources."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

KNOWN_NON_CHAPTER_FILES = {
    "chapters.json",
    "file_chapter_map.json",
    "file_chapter_map.txt",
}


@dataclass(frozen=True)
class ChapterContent:
    index: int
    title: str
    text: str
    source_path: Path


def _numeric_sort_key(path: Path) -> tuple:
    match = re.search(r"(\d+)", path.stem)
    num = int(match.group(1)) if match else 10**9
    return (num, path.name.lower())


def _first_non_empty_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _extract_text_from_json_item(item: object) -> Optional[str]:
    if isinstance(item, str):
        return item.strip()
    if not isinstance(item, dict):
        return None
    for key in ("text", "content", "body", "chapter_text"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _extract_title_from_json_item(item: object, default_title: str) -> str:
    if isinstance(item, dict):
        for key in ("title", "name", "chapter_title"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return default_title


def _load_from_chapters_index(chapters_dir: Path) -> List[ChapterContent]:
    index_path = chapters_dir / "chapters.json"
    if not index_path.is_file():
        return []

    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []

    chapters = payload.get("chapters")
    if not isinstance(chapters, list):
        return []

    items: List[ChapterContent] = []
    for idx, chapter in enumerate(chapters, start=1):
        if not isinstance(chapter, dict):
            continue
        file_name = chapter.get("file")
        if not isinstance(file_name, str) or not file_name.strip():
            continue
        source_path = chapters_dir / file_name
        if not source_path.is_file():
            continue

        text = source_path.read_text(encoding="utf-8").strip()
        title = chapter.get("title")
        if not isinstance(title, str) or not title.strip():
            title = _first_non_empty_line(text) or f"Chapter {idx:02d}"
        items.append(
            ChapterContent(
                index=idx,
                title=title.strip(),
                text=text,
                source_path=source_path,
            )
        )
    return items


def _iter_chapter_text_files(chapters_dir: Path) -> Iterable[Path]:
    for path in sorted(chapters_dir.iterdir(), key=_numeric_sort_key):
        if not path.is_file():
            continue
        if path.name in KNOWN_NON_CHAPTER_FILES:
            continue
        if path.name.startswith("._"):
            continue
        if path.suffix.lower() not in (".txt", ".md"):
            continue
        yield path


def _load_from_text_files(chapters_dir: Path) -> List[ChapterContent]:
    items: List[ChapterContent] = []
    for idx, path in enumerate(_iter_chapter_text_files(chapters_dir), start=1):
        text = path.read_text(encoding="utf-8").strip()
        title = _first_non_empty_line(text) or path.stem.replace("_", " ").strip()
        items.append(
            ChapterContent(
                index=idx,
                title=title,
                text=text,
                source_path=path,
            )
        )
    return items


def _load_from_json_files(chapters_dir: Path) -> List[ChapterContent]:
    json_files = sorted(
        (
            path
            for path in chapters_dir.glob("*.json")
            if path.is_file() and path.name not in KNOWN_NON_CHAPTER_FILES
        ),
        key=_numeric_sort_key,
    )

    collected: List[ChapterContent] = []
    for path in json_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        chapter_entries: List[object] = []
        if isinstance(payload, dict):
            if isinstance(payload.get("chapters"), list):
                chapter_entries = payload["chapters"]
            elif any(key in payload for key in ("text", "content", "body", "chapter_text")):
                chapter_entries = [payload]
        elif isinstance(payload, list):
            chapter_entries = payload

        for entry in chapter_entries:
            idx = len(collected) + 1
            default_title = f"Chapter {idx:02d}"
            text = _extract_text_from_json_item(entry)
            if not text:
                continue
            title = _extract_title_from_json_item(entry, default_title)
            collected.append(
                ChapterContent(
                    index=idx,
                    title=title,
                    text=text,
                    source_path=path,
                )
            )

    return collected


def load_chapters(chapters_dir: Path) -> List[ChapterContent]:
    if not chapters_dir.exists() or not chapters_dir.is_dir():
        raise FileNotFoundError(f"Chapters directory not found: {chapters_dir}")

    from_index = _load_from_chapters_index(chapters_dir)
    if from_index:
        return from_index

    from_text = _load_from_text_files(chapters_dir)
    if from_text:
        return from_text

    from_json = _load_from_json_files(chapters_dir)
    if from_json:
        return from_json

    raise ValueError(
        f"No chapter content found in {chapters_dir}. "
        "Expected chapters.json, chapter .txt/.md files, or chapter .json files."
    )
