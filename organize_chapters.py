#!/usr/bin/env python3
"""Organize edited transcript paragraphs into chapters using an LLM.

Pipeline:
  1) Read *.edited.txt files and split into paragraphs
  2) Generate metadata (summary, tags, narrative stage) per paragraph
  3) Generate chapter outline
  4) Assign paragraphs to chapters
  5) Write chapter draft files

Dependencies:
  - pip install openai python-dotenv
  - pip install azure-cognitiveservices-speech (only if using --generate-audio)

Environment variables:
  - AZURE_OPENAI_API_KEY (or AZURE_API_KEY)
  - AZURE_OPENAI_ENDPOINT
  - AZURE_OPENAI_CHAT_DEPLOYMENT_NAME
  - AZURE_OPENAI_API_VERSION (optional, default: 2024-02-01)
  - AZURE_SPEECH_KEY (required only if using --generate-audio)
  - AZURE_SPEECH_REGION (required only if using --generate-audio)
  - AZURE_TTS_VOICE (optional, default: en-US-JennyNeural)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit, urlunsplit

from openai import (
    APIConnectionError,
    APIStatusError,
    AzureOpenAI,
    NotFoundError,
    RateLimitError,
)

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

DEFAULT_API_VERSION = "2024-02-01"
DEFAULT_RETRY_COUNT = 5
DEFAULT_RETRY_BACKOFF_SECONDS = 5
DEFAULT_RETRY_MAX_SECONDS = 60
DEFAULT_SUFFIX = ".edited"
DEFAULT_CHAPTER_COUNT = 10
DEFAULT_BATCH_CHARS = 6000
DEFAULT_MAX_COMPLETION_TOKENS = 1200

META_PROMPT = """You are a book editor. For each paragraph below, return a JSON array.
Each item must include:
- id: the paragraph id exactly as provided
- summary: 1-2 sentence summary
- tags: 1-3 short topic tags
- narrative_stage: one of [early, middle, late]
- time_clues: a short string if a time cue exists, otherwise null
- key_entities: list of key people/places/things
Return ONLY valid JSON."""

OUTLINE_PROMPT = """You are structuring a nonfiction book from paragraph summaries.
Create {chapter_count} chapters that best organize the material.
Return JSON with key "chapters": a list of objects with:
- id: "ch01", "ch02", ...
- title: short title
- description: 1-2 sentences
- tags: 2-4 tags
Return ONLY valid JSON."""

ASSIGN_PROMPT = """Assign each paragraph to the most fitting chapter.
Return JSON array of objects: {{"id": "...", "chapter_id": "ch01"}}.
Return ONLY valid JSON."""


@dataclass
class Paragraph:
    pid: str
    source_file: str
    source_index: int
    text: str


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _load_env() -> None:
    script_dir = Path(__file__).resolve().parent
    env_candidates = [script_dir / ".env", Path.cwd() / ".env"]
    if load_dotenv is not None:
        for env_path in env_candidates:
            load_dotenv(dotenv_path=env_path, override=False)
        return
    for env_path in env_candidates:
        _load_env_file(env_path)


def _require_env(name: str, fallbacks: Iterable[str] = ()) -> str:
    value = os.getenv(name)
    if not value:
        for alt in fallbacks:
            alt_value = os.getenv(alt)
            if alt_value:
                os.environ[name] = alt_value
                value = alt_value
                break
    if not value:
        raise SystemExit(f"Missing required environment variable: {name}")
    return value


def _normalize_endpoint(endpoint: str) -> Tuple[str, Optional[str], Optional[str]]:
    split = urlsplit(endpoint.strip())
    if not split.scheme or not split.netloc:
        return endpoint, None, None
    deployment = None
    api_version = None
    if split.query:
        qs = parse_qs(split.query)
        if qs.get("api-version"):
            api_version = qs["api-version"][0]
    path = split.path or ""
    if "/openai/deployments/" in path:
        prefix, _, remainder = path.partition("/openai/deployments/")
        parts = remainder.split("/")
        if parts and parts[0]:
            deployment = parts[0]
        path = prefix
    base = urlunsplit((split.scheme, split.netloc, path.rstrip("/"), "", ""))
    return base, deployment, api_version


def _extract_json(text: str) -> object:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    match = re.search(r"(\{[\s\S]*\}|\[[\s\S]*\])", text)
    if not match:
        raise ValueError("No JSON found in response")
    payload = match.group(1)
    return json.loads(payload)


def _extract_error_message(exc: BaseException) -> str:
    if isinstance(exc, APIStatusError):
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                data = response.json()
                if isinstance(data, dict):
                    err = data.get("error")
                    if isinstance(err, dict) and err.get("message"):
                        return str(err["message"])
                    return str(data)
            except Exception:  # noqa: BLE001
                try:
                    return response.text
                except Exception:  # noqa: BLE001
                    pass
    return str(exc)


def _chat_completion(
    client: AzureOpenAI,
    deployment: str,
    messages: List[dict],
    max_completion_tokens: int,
) -> object:
    params = {
        "model": deployment,
        "messages": messages,
        "max_completion_tokens": max_completion_tokens,
    }
    try:
        return client.chat.completions.create(**params)
    except APIStatusError as exc:
        message = _extract_error_message(exc)
        if (
            getattr(exc, "status_code", None) == 400
            and "max_completion_tokens" in message
        ):
            fallback = dict(params)
            fallback.pop("max_completion_tokens", None)
            fallback["max_tokens"] = max_completion_tokens
            return client.chat.completions.create(**fallback)
        raise


def _call_with_retries(
    client: AzureOpenAI,
    deployment: str,
    messages: List[dict],
    max_completion_tokens: int,
) -> str:
    last_error: Optional[BaseException] = None
    for attempt in range(DEFAULT_RETRY_COUNT + 1):
        try:
            response = _chat_completion(
                client=client,
                deployment=deployment,
                messages=messages,
                max_completion_tokens=max_completion_tokens,
            )
            content = response.choices[0].message.content
            if not content:
                return ""
            return content.strip()
        except NotFoundError as exc:
            raise SystemExit(
                "Azure OpenAI returned 404 (Resource not found). "
                "Check AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_CHAT_DEPLOYMENT_NAME, "
                "and AZURE_OPENAI_API_VERSION in your .env."
            ) from exc
        except (APIConnectionError, RateLimitError, APIStatusError) as exc:
            last_error = exc
            status = getattr(exc, "status_code", None)
            if isinstance(exc, APIStatusError) and status not in (
                408,
                409,
                425,
                429,
                500,
                502,
                503,
                504,
            ):
                break
            if attempt >= DEFAULT_RETRY_COUNT:
                break
            backoff = min(DEFAULT_RETRY_MAX_SECONDS, DEFAULT_RETRY_BACKOFF_SECONDS * (2**attempt))
            print(
                f"Transient error ({type(exc).__name__}); retrying in {backoff}s",
                file=sys.stderr,
            )
            time.sleep(backoff)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            break
    if last_error is not None:
        print(_extract_error_message(last_error), file=sys.stderr)
    raise SystemExit("LLM call failed after retries.") from last_error


def _iter_text_files(folder: Path, suffix: str) -> List[Path]:
    items: List[Path] = []
    for path in folder.rglob(f"*{suffix}.txt"):
        if not path.is_file():
            continue
        if path.name.startswith("._"):
            continue
        items.append(path)
    return sorted(items)


def _split_paragraphs(text: str) -> List[str]:
    raw_parts = re.split(r"\n\s*\n+", text.strip())
    parts: List[str] = []
    for part in raw_parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            parts.append(cleaned)
    return parts


def _batch_paragraphs(paragraphs: List[Paragraph], max_chars: int) -> List[List[Paragraph]]:
    batches: List[List[Paragraph]] = []
    current: List[Paragraph] = []
    current_len = 0
    for para in paragraphs:
        addition = len(para.text) + len(para.pid) + 20
        if current and current_len + addition > max_chars:
            batches.append(current)
            current = []
            current_len = 0
        current.append(para)
        current_len += addition
    if current:
        batches.append(current)
    return batches


def _load_jsonl(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    data: Dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        pid = obj.get("id")
        if pid:
            data[pid] = obj
    return data


def _append_jsonl(path: Path, records: Iterable[dict]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _slugify(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_") or "chapter"


def _write_chapters(
    out_dir: Path,
    outline: dict,
    paragraphs: Dict[str, Paragraph],
    metadata: Dict[str, dict],
    assignments: Dict[str, str],
    file_order: Dict[str, int],
) -> None:
    chapters = outline.get("chapters", [])
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_rank = {"early": 0, "middle": 1, "late": 2}

    chapter_map: Dict[str, List[str]] = {ch["id"]: [] for ch in chapters}
    for pid, chapter_id in assignments.items():
        if chapter_id in chapter_map:
            chapter_map[chapter_id].append(pid)

    chapter_index = []
    file_chapter_counts: Dict[str, Dict[str, int]] = {}

    for idx, chapter in enumerate(chapters, start=1):
        chapter_id = chapter["id"]
        title = chapter.get("title") or f"Chapter {idx}"
        safe_title = _slugify(title)
        filename = f"Chapter_{idx:02d}_{safe_title}.txt"
        path = out_dir / filename

        pids = chapter_map.get(chapter_id, [])

        def _sort_key(pid: str) -> Tuple[int, int, int]:
            meta = metadata.get(pid, {})
            stage = meta.get("narrative_stage", "middle")
            para = paragraphs[pid]
            return (
                stage_rank.get(stage, 1),
                file_order.get(para.source_file, 0),
                para.source_index,
            )

        ordered = sorted(pids, key=_sort_key)

        lines = [title, "", chapter.get("description", "").strip(), ""]
        for pid in ordered:
            para = paragraphs[pid]
            file_chapter_counts.setdefault(para.source_file, {})
            file_chapter_counts[para.source_file][chapter_id] = (
                file_chapter_counts[para.source_file].get(chapter_id, 0) + 1
            )
            lines.append(paragraphs[pid].text)
            lines.append("")

        path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
        chapter_index.append(
            {
                "id": chapter_id,
                "title": title,
                "file": filename,
                "description": chapter.get("description", "").strip(),
                "tags": chapter.get("tags", []),
                "paragraph_ids": ordered,
                "source_files": sorted({paragraphs[pid].source_file for pid in ordered}),
            }
        )

    (out_dir / "chapters.json").write_text(
        json.dumps({"chapters": chapter_index}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    chapter_title_map = {ch["id"]: ch.get("title", "") for ch in chapter_index}
    file_map_json: Dict[str, List[dict]] = {}
    lines = ["file\\tchapters"]
    for file_name, counts in sorted(file_chapter_counts.items()):
        chapter_entries = []
        for chapter_id, count in sorted(counts.items()):
            title = chapter_title_map.get(chapter_id, "")
            chapter_entries.append(
                {
                    "chapter_id": chapter_id,
                    "title": title,
                    "paragraph_count": count,
                }
            )
        file_map_json[file_name] = chapter_entries
        chapter_labels = ", ".join(
            f"{entry['chapter_id']} ({entry['title']}) x{entry['paragraph_count']}"
            for entry in chapter_entries
        )
        lines.append(f"{file_name}\\t{chapter_labels}")

    (out_dir / "file_chapter_map.json").write_text(
        json.dumps(file_map_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "file_chapter_map.txt").write_text(
        "\\n".join(lines) + "\\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Organize edited transcript paragraphs into chapters."
    )
    parser.add_argument(
        "--input",
        default=".",
        help="Folder containing *.edited.txt files (default: current directory)",
    )
    parser.add_argument(
        "--suffix",
        default=DEFAULT_SUFFIX,
        help="Suffix for edited files (default: .edited)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Working directory for metadata/output (default: <input>/book_build)",
    )
    parser.add_argument(
        "--chapters",
        type=int,
        default=DEFAULT_CHAPTER_COUNT,
        help=f"Number of chapters to create (default: {DEFAULT_CHAPTER_COUNT})",
    )
    parser.add_argument(
        "--batch-chars",
        type=int,
        default=DEFAULT_BATCH_CHARS,
        help=f"Approx chars per metadata batch (default: {DEFAULT_BATCH_CHARS})",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=DEFAULT_MAX_COMPLETION_TOKENS,
        help=f"Max completion tokens (default: {DEFAULT_MAX_COMPLETION_TOKENS})",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Limit number of files to process",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild metadata/outline/assignments from scratch",
    )
    parser.add_argument(
        "--generate-audio",
        action="store_true",
        help="Generate chapter audio after chapter files are written",
    )
    parser.add_argument(
        "--audio-output",
        default=None,
        help=(
            "Folder for generated chapter audio "
            "(default: <work-dir>/audiobook/output)"
        ),
    )
    parser.add_argument(
        "--audio-voice",
        default=None,
        help="Override AZURE_TTS_VOICE for this run (e.g., en-US-JennyNeural)",
    )
    parser.add_argument(
        "--audio-rate",
        default="-8%",
        help='SSML prosody rate for narration (default: "-8%%")',
    )
    parser.add_argument(
        "--audio-paragraph-pause-ms",
        type=int,
        default=600,
        help="Pause between paragraphs in milliseconds (default: 600)",
    )
    parser.add_argument(
        "--audio-limit",
        type=int,
        default=None,
        help="Optional chapter limit for test runs (e.g., --audio-limit 1)",
    )
    args = parser.parse_args()

    input_dir = Path(args.input).expanduser().resolve()
    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else input_dir / "book_build"
    )
    work_dir.mkdir(parents=True, exist_ok=True)

    _load_env()

    api_key = _require_env("AZURE_OPENAI_API_KEY", ("AZURE_API_KEY",))
    endpoint_raw = _require_env("AZURE_OPENAI_ENDPOINT")
    deployment_env = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
    api_version_env = os.getenv("AZURE_OPENAI_API_VERSION") or os.getenv("OPENAI_API_VERSION")

    endpoint, deployment_from_url, api_version_from_url = _normalize_endpoint(endpoint_raw)
    deployment = deployment_env or deployment_from_url
    if not deployment:
        raise SystemExit(
            "Missing deployment name. Set AZURE_OPENAI_CHAT_DEPLOYMENT_NAME in your .env."
        )
    api_version = api_version_env or api_version_from_url or DEFAULT_API_VERSION

    client = AzureOpenAI(
        api_key=api_key,
        api_version=api_version,
        azure_endpoint=endpoint,
    )

    files = _iter_text_files(input_dir, args.suffix)
    if not files:
        print(f"No {args.suffix}.txt files found in {input_dir}")
        return

    if args.limit_files:
        files = files[: max(0, args.limit_files)]

    paragraphs: List[Paragraph] = []
    file_order: Dict[str, int] = {}
    for idx, path in enumerate(files):
        file_order[path.name] = idx
        text = path.read_text(encoding="utf-8")
        paras = _split_paragraphs(text)
        for p_idx, para in enumerate(paras, start=1):
            pid = f"{path.stem}#{p_idx:03d}"
            paragraphs.append(
                Paragraph(
                    pid=pid,
                    source_file=path.name,
                    source_index=p_idx,
                    text=para,
                )
            )

    meta_path = work_dir / "metadata.jsonl"
    assignment_path = work_dir / "assignments.jsonl"
    outline_path = work_dir / "outline.json"

    metadata = {} if args.force else _load_jsonl(meta_path)
    assignments = {} if args.force else _load_jsonl(assignment_path)

    pending_meta = [p for p in paragraphs if p.pid not in metadata]
    if pending_meta:
        batches = _batch_paragraphs(pending_meta, args.batch_chars)
        print(f"Generating metadata for {len(pending_meta)} paragraphs in {len(batches)} batches...")
        for b_idx, batch in enumerate(batches, start=1):
            items = [f"ID: {p.pid}\nTEXT: {p.text}" for p in batch]
            prompt = META_PROMPT + "\n\n" + "\n\n".join(items)
            messages = [
                {"role": "system", "content": META_PROMPT},
                {"role": "user", "content": "\n\n".join(items)},
            ]
            response_text = _call_with_retries(
                client=client,
                deployment=deployment,
                messages=messages,
                max_completion_tokens=args.max_completion_tokens,
            )
            parsed = _extract_json(response_text)
            if not isinstance(parsed, list):
                raise SystemExit("Metadata response was not a JSON list.")
            _append_jsonl(meta_path, parsed)
            for item in parsed:
                pid = item.get("id")
                if pid:
                    metadata[pid] = item
            print(f"  Batch {b_idx}/{len(batches)} complete")

    outline = None
    if not args.force and outline_path.exists():
        outline = json.loads(outline_path.read_text(encoding="utf-8"))
    if outline is None:
        print("Generating chapter outline...")
        summaries = [
            {
                "id": p.pid,
                "summary": metadata.get(p.pid, {}).get("summary", ""),
                "tags": metadata.get(p.pid, {}).get("tags", []),
            }
            for p in paragraphs
        ]
        outline_prompt = OUTLINE_PROMPT.format(chapter_count=args.chapters)
        messages = [
            {"role": "system", "content": outline_prompt},
            {"role": "user", "content": json.dumps(summaries, ensure_ascii=False)},
        ]
        response_text = _call_with_retries(
            client=client,
            deployment=deployment,
            messages=messages,
            max_completion_tokens=args.max_completion_tokens,
        )
        outline = _extract_json(response_text)
        outline_path.write_text(
            json.dumps(outline, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if "chapters" not in outline:
        raise SystemExit("Outline missing chapters.")

    pending_assign = [p for p in paragraphs if p.pid not in assignments]
    if pending_assign:
        print(f"Assigning {len(pending_assign)} paragraphs to chapters...")
        chapter_brief = [
            {
                "id": ch.get("id"),
                "title": ch.get("title"),
                "description": ch.get("description"),
                "tags": ch.get("tags", []),
            }
            for ch in outline.get("chapters", [])
        ]
        batches = _batch_paragraphs(pending_assign, args.batch_chars)
        for b_idx, batch in enumerate(batches, start=1):
            items = [
                {
                    "id": p.pid,
                    "summary": metadata.get(p.pid, {}).get("summary", ""),
                    "tags": metadata.get(p.pid, {}).get("tags", []),
                }
                for p in batch
            ]
            messages = [
                {"role": "system", "content": ASSIGN_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps({"chapters": chapter_brief, "items": items}, ensure_ascii=False),
                },
            ]
            response_text = _call_with_retries(
                client=client,
                deployment=deployment,
                messages=messages,
                max_completion_tokens=args.max_completion_tokens,
            )
            parsed = _extract_json(response_text)
            if not isinstance(parsed, list):
                raise SystemExit("Assignment response was not a JSON list.")
            _append_jsonl(assignment_path, parsed)
            for item in parsed:
                pid = item.get("id")
                chapter_id = item.get("chapter_id")
                if pid and chapter_id:
                    assignments[pid] = chapter_id
            print(f"  Batch {b_idx}/{len(batches)} complete")

    paragraph_map = {p.pid: p for p in paragraphs}
    assignments_map = {pid: value.get("chapter_id", value) for pid, value in assignments.items()}

    chapters_dir = work_dir / "chapters"
    _write_chapters(
        out_dir=chapters_dir,
        outline=outline,
        paragraphs=paragraph_map,
        metadata=metadata,
        assignments=assignments_map,
        file_order=file_order,
    )

    print(f"Chapters written to: {chapters_dir}")

    if args.generate_audio:
        try:
            from audiobook.pipeline import generate_audiobook_for_book
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(
                "Unable to import audiobook generation module. "
                "Ensure dependencies are installed, including "
                "azure-cognitiveservices-speech."
            ) from exc

        audio_output_dir = (
            Path(args.audio_output).expanduser().resolve()
            if args.audio_output
            else work_dir / "audiobook" / "output"
        )

        try:
            report = generate_audiobook_for_book(
                chapters_dir=chapters_dir,
                output_dir=audio_output_dir,
                voice_override=args.audio_voice,
                rate=args.audio_rate,
                paragraph_pause_ms=args.audio_paragraph_pause_ms,
                limit=args.audio_limit,
                prefer_mp3=True,
            )
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            raise SystemExit(f"Audiobook generation setup failed: {exc}") from exc

        print(f"Audiobook output folder: {report.output_dir}")
        print(f"Generated chapter audio files: {len(report.generated_files)}")
        if report.skipped_empty:
            print(f"Skipped empty chapters: {len(report.skipped_empty)}")
        if report.failures:
            print(f"Chapters with synthesis errors: {len(report.failures)}")


if __name__ == "__main__":
    main()
