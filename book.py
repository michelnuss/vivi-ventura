#!/usr/bin/env python3
"""Transcribe MP4 files in a folder using Azure OpenAI Whisper deployment.

Dependencies:
  - pip install openai python-dotenv
  - ffmpeg available on PATH

Environment variables:
  - AZURE_OPENAI_API_KEY
  - AZURE_OPENAI_ENDPOINT
  - AZURE_OPENAI_DEPLOYMENT_NAME (or AZURE_OPENAI_DEPLOYMENT_ID)
  - AZURE_OPENAI_API_VERSION (optional, default: 2024-02-01)
  - AZURE_OPENAI_RETRY_COUNT (optional, default: 5)
  - AZURE_OPENAI_RETRY_BACKOFF_SECONDS (optional, default: 5)
  - AZURE_OPENAI_RETRY_MAX_SECONDS (optional, default: 60)
  - AZURE_OPENAI_WORKERS (optional, default: 1)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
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
DEFAULT_MAX_MB = 25
DEFAULT_SEGMENT_SECONDS = 1800
DEFAULT_AUDIO_BITRATE = "64k"  # Constant bitrate for predictable segment sizes
DEFAULT_AUDIO_RATE = "16000"
DEFAULT_AUDIO_CHANNELS = "1"
SUPPORTED_EXTS = (".mp4", ".m4v")
DEFAULT_MAX_SECONDS_DIARIZE = 1500
DEFAULT_SEGMENT_SAFETY_SECONDS = 5
DEFAULT_RETRY_COUNT = 5
DEFAULT_RETRY_BACKOFF_SECONDS = 5
DEFAULT_RETRY_MAX_SECONDS = 60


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
    # Prefer .env in the script directory, then current working directory.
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


def _run(cmd: List[str]) -> None:
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.strip() or exc.stdout.strip() or "Command failed"
        raise SystemExit(f"Command failed: {' '.join(cmd)}\n{message}") from exc


def _ensure_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH. Install ffmpeg to proceed.")
    if shutil.which("ffprobe") is None:
        raise SystemExit("ffprobe not found on PATH. Install ffmpeg to proceed.")


def _iter_media_files(folder: Path, extensions: Iterable[str]) -> List[Path]:
    exts = {ext.lower() for ext in extensions}
    items: List[Path] = []
    for path in folder.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith("._"):
            continue
        if path.suffix.lower() in exts:
            items.append(path)
    return sorted(items)


def _extract_audio(src: Path, dst: Path) -> None:
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ac",
            DEFAULT_AUDIO_CHANNELS,
            "-ar",
            DEFAULT_AUDIO_RATE,
            "-b:a",
            DEFAULT_AUDIO_BITRATE,
            str(dst),
        ]
    )


def _segment_audio(src: Path, dst_pattern: Path, segment_seconds: int) -> None:
    _run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-f",
            "segment",
            "-segment_time",
            str(segment_seconds),
            "-reset_timestamps",
            "1",
            "-c:a",
            "libmp3lame",
            "-b:a",
            DEFAULT_AUDIO_BITRATE,
            str(dst_pattern),
        ]
    )


def _get_duration_seconds(src: Path) -> Optional[float]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(src),
    ]
    try:
        result = subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except subprocess.CalledProcessError:
        return None
    value = result.stdout.strip()
    try:
        return float(value)
    except ValueError:
        return None


def _transcribe_file(
    client: AzureOpenAI,
    deployment: str,
    audio_path: Path,
    language: Optional[str],
    chunking_strategy: Optional[str],
    retry_count: int,
    retry_backoff_seconds: int,
    retry_max_seconds: int,
) -> str:
    with audio_path.open("rb") as audio:
        params = {
            "file": audio,
            "model": deployment,
            "language": language or None,
        }
        if chunking_strategy:
            params["chunking_strategy"] = chunking_strategy

        last_error: Optional[BaseException] = None
        for attempt in range(retry_count + 1):
            try:
                result = client.audio.transcriptions.create(**params)
                if hasattr(result, "text"):
                    return result.text
                return str(result)
            except NotFoundError as exc:
                raise SystemExit(
                    "Azure OpenAI returned 404 (Resource not found). "
                    "Check AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT_NAME, "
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
                if attempt >= retry_count:
                    break
                backoff = min(retry_max_seconds, retry_backoff_seconds * (2**attempt))
                sys.stderr.write(
                    f"Transient error ({type(exc).__name__}); retrying in {backoff}s\n"
                )
                sys.stderr.flush()
                time.sleep(backoff)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                break

        raise SystemExit(
            "Transcription failed after retries. "
            "You can rerun and it will skip completed files."
        ) from last_error


def _write_output(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _progress_bar(done: int, total: int, width: int = 20) -> str:
    if total <= 0:
        total = 1
    done = max(0, min(done, total))
    filled = int(width * done / total)
    return f"[{'#' * filled}{'-' * (width - filled)}]"


def _prompt_limit(total: int) -> int:
    if total <= 0:
        return 0
    if not sys.stdin.isatty():
        return total
    while True:
        raw = input(f"How many files to transcribe now? (1-{total}, or 'all'): ").strip()
        if not raw or raw.lower() == "all":
            return total
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number or 'all'.")
            continue
        if 1 <= value <= total:
            return value
        print(f"Please enter a number between 1 and {total}.")


def _build_targets(
    files: List[Path],
    input_dir: Path,
    output_dir: Path,
    force: bool,
) -> List[Tuple[Path, Path]]:
    targets: List[Tuple[Path, Path]] = []
    for src in files:
        relative = src.relative_to(input_dir)
        out_file = (output_dir / relative).with_suffix(".txt")
        if out_file.exists() and not force:
            continue
        targets.append((src, out_file))
    return targets


def transcribe_folder(
    input_dir: Path,
    output_dir: Path,
    extensions: Iterable[str],
    force: bool,
    limit: Optional[int],
    max_mb: Optional[int],
    segment_seconds: int,
    language: Optional[str],
    workers: Optional[int],
) -> None:
    _load_env()
    _ensure_ffmpeg()

    if max_mb is None:
        max_mb = int(os.getenv("AZURE_OPENAI_MAX_MB", DEFAULT_MAX_MB))

    api_key = _require_env("AZURE_OPENAI_API_KEY", ("AZURE_API_KEY",))
    endpoint_raw = _require_env("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME") or os.getenv(
        "AZURE_OPENAI_DEPLOYMENT_ID"
    )
    api_version_env = os.getenv("AZURE_OPENAI_API_VERSION") or os.getenv("OPENAI_API_VERSION")

    endpoint, deployment_from_url, api_version_from_url = _normalize_endpoint(endpoint_raw)
    if deployment_from_url and not deployment:
        deployment = deployment_from_url
    if not deployment:
        raise SystemExit(
            "Missing deployment name. Set AZURE_OPENAI_DEPLOYMENT_NAME or AZURE_OPENAI_DEPLOYMENT_ID."
        )
    api_version = api_version_env or api_version_from_url or DEFAULT_API_VERSION

    max_seconds_env = os.getenv("AZURE_OPENAI_MAX_SECONDS")
    if max_seconds_env:
        try:
            max_seconds = int(max_seconds_env)
        except ValueError:
            raise SystemExit("AZURE_OPENAI_MAX_SECONDS must be an integer number of seconds.")
    else:
        max_seconds = DEFAULT_MAX_SECONDS_DIARIZE if "diarize" in deployment.lower() else 0

    if max_seconds:
        safe_segment_seconds = max(1, max_seconds - DEFAULT_SEGMENT_SAFETY_SECONDS)
        if segment_seconds > safe_segment_seconds:
            segment_seconds = safe_segment_seconds

    if workers is None:
        workers_env = os.getenv("AZURE_OPENAI_WORKERS", "1")
        try:
            workers = int(workers_env)
        except ValueError:
            raise SystemExit("AZURE_OPENAI_WORKERS must be an integer.")
    if workers < 1:
        workers = 1

    retry_env = os.getenv("AZURE_OPENAI_RETRY_COUNT")
    if retry_env:
        try:
            retry_count = int(retry_env)
        except ValueError:
            raise SystemExit("AZURE_OPENAI_RETRY_COUNT must be an integer.")
    else:
        retry_count = DEFAULT_RETRY_COUNT

    retry_backoff_env = os.getenv("AZURE_OPENAI_RETRY_BACKOFF_SECONDS")
    if retry_backoff_env:
        try:
            retry_backoff_seconds = int(retry_backoff_env)
        except ValueError:
            raise SystemExit("AZURE_OPENAI_RETRY_BACKOFF_SECONDS must be an integer.")
    else:
        retry_backoff_seconds = DEFAULT_RETRY_BACKOFF_SECONDS

    retry_max_env = os.getenv("AZURE_OPENAI_RETRY_MAX_SECONDS")
    if retry_max_env:
        try:
            retry_max_seconds = int(retry_max_env)
        except ValueError:
            raise SystemExit("AZURE_OPENAI_RETRY_MAX_SECONDS must be an integer.")
    else:
        retry_max_seconds = DEFAULT_RETRY_MAX_SECONDS

    client_local = threading.local()

    def _get_client() -> AzureOpenAI:
        client = getattr(client_local, "client", None)
        if client is None:
            client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint,
            )
            client_local.client = client
        return client

    print_lock = threading.Lock()

    def _log(message: str) -> None:
        with print_lock:
            print(message)

    files = _iter_media_files(input_dir, extensions)
    if not files:
        print(f"No files found in {input_dir} with extensions: {', '.join(extensions)}")
        return

    max_bytes = max_mb * 1024 * 1024

    targets = _build_targets(files, input_dir, output_dir, force)
    if not targets:
        print("No pending files to transcribe.")
        return

    pending_count = len(targets)
    total_count = len(files)
    if not force and pending_count < total_count:
        print(f"Pending files: {pending_count} (skipping {total_count - pending_count} already done)")
    else:
        print(f"Pending files: {pending_count}")

    if limit is None:
        limit = _prompt_limit(pending_count)
    limit = max(0, min(limit, pending_count))

    chunking_strategy = "auto" if "diarize" in deployment.lower() else None

    def _process_target(src: Path, out_file: Path) -> Optional[str]:
        try:
            _log(f"Transcribing: {src}")
            with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp:
                tmp_dir = Path(tmp)
                audio_path = tmp_dir / f"{src.stem}.mp3"
                _extract_audio(src, audio_path)

                duration = _get_duration_seconds(audio_path)

                if audio_path.stat().st_size <= max_bytes and (
                    not max_seconds or not duration or duration <= max_seconds
                ):
                    _log(f"Progress {src.name}: {_progress_bar(0, 1)} 0/1")
                    text = _transcribe_file(
                        _get_client(),
                        deployment,
                        audio_path,
                        language,
                        chunking_strategy,
                        retry_count,
                        retry_backoff_seconds,
                        retry_max_seconds,
                    )
                    _write_output(out_file, text)
                    _log(f"Progress {src.name}: {_progress_bar(1, 1)} 1/1")
                    return None

                segments_dir = tmp_dir / "segments"
                segments_dir.mkdir(parents=True, exist_ok=True)
                segment_pattern = segments_dir / f"{src.stem}_%04d.mp3"
                _segment_audio(audio_path, segment_pattern, segment_seconds)
                segments = sorted(segments_dir.glob("*.mp3"))
                if not segments:
                    return "Segmentation produced no audio chunks."

                parts: List[str] = []
                total_chunks = len(segments)
                _log(f"Progress {src.name}: {_progress_bar(0, total_chunks)} 0/{total_chunks}")
                for idx, segment in enumerate(segments, start=1):
                    if segment.stat().st_size > max_bytes:
                        return (
                            f"Segment {segment.name} is larger than {max_mb}MB. "
                            "Reduce --segment-seconds to create smaller chunks."
                        )
                    _log(f"  Chunk {idx}/{total_chunks}: {segment.name}")
                    parts.append(
                        _transcribe_file(
                            _get_client(),
                            deployment,
                            segment,
                            language,
                            chunking_strategy,
                            retry_count,
                            retry_backoff_seconds,
                            retry_max_seconds,
                        )
                    )
                    _log(
                        f"Progress {src.name}: {_progress_bar(idx, total_chunks)} "
                        f"{idx}/{total_chunks}"
                    )

                _write_output(out_file, "\n\n".join(parts))
                return None
        except Exception as exc:  # noqa: BLE001
            return f"{type(exc).__name__}: {exc}"

    selected_targets = targets[:limit]
    if workers == 1 or len(selected_targets) <= 1:
        errors: List[Tuple[Path, str]] = []
        for src, out_file in selected_targets:
            error = _process_target(src, out_file)
            if error:
                errors.append((src, error))
        if errors:
            for src, error in errors:
                _log(f"ERROR: {src}: {error}")
            raise SystemExit(f"Completed with {len(errors)} error(s).")
        return

    errors: List[Tuple[Path, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_process_target, src, out_file): (src, out_file)
            for src, out_file in selected_targets
        }
        for future in concurrent.futures.as_completed(future_map):
            src, _ = future_map[future]
            try:
                error = future.result()
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
            if error:
                errors.append((src, error))

    if errors:
        for src, error in errors:
            _log(f"ERROR: {src}: {error}")
        raise SystemExit(f"Completed with {len(errors)} error(s).")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transcribe MP4 files in a folder using Azure OpenAI Whisper."
    )
    parser.add_argument(
        "--input",
        default=".",
        help="Folder containing MP4 files (default: current directory)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Folder to write transcript .txt files (default: same folder as input)",
    )
    parser.add_argument(
        "--ext",
        action="append",
        default=None,
        help="File extension to include (repeatable). Defaults: .mp4, .m4v",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe even if output file exists",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of files to transcribe this run (default: prompt)",
    )
    parser.add_argument(
        "--max-mb",
        type=int,
        default=None,
        help=f"Max file size in MB before chunking (default: {DEFAULT_MAX_MB})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of files to process in parallel (default: 1)",
    )
    parser.add_argument(
        "--segment-seconds",
        type=int,
        default=DEFAULT_SEGMENT_SECONDS,
        help=f"Chunk length in seconds when splitting (default: {DEFAULT_SEGMENT_SECONDS})",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Optional language code (e.g., en, es) to improve accuracy",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_dir = Path(args.input).expanduser().resolve()
    output_dir = input_dir if args.output is None else Path(args.output).expanduser().resolve()

    extensions = args.ext if args.ext else SUPPORTED_EXTS

    transcribe_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        extensions=extensions,
        force=args.force,
        limit=args.limit,
        max_mb=args.max_mb,
        segment_seconds=args.segment_seconds,
        language=args.language,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
