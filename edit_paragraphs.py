#!/usr/bin/env python3
"""Polish transcript paragraphs into book-ready prose.

Dependencies:
  - pip install openai python-dotenv

Environment variables:
  - AZURE_OPENAI_API_KEY (or AZURE_API_KEY)
  - AZURE_OPENAI_ENDPOINT
  - AZURE_OPENAI_CHAT_DEPLOYMENT_NAME
  - AZURE_OPENAI_API_VERSION (optional, default: 2024-02-01)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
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
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_COMPLETION_TOKENS = 800
DEFAULT_RETRY_COUNT = 5
DEFAULT_RETRY_BACKOFF_SECONDS = 5
DEFAULT_RETRY_MAX_SECONDS = 60

DEFAULT_SYSTEM_PROMPT = (
    "You are a professional book editor. Rewrite each paragraph to read like "
    "clean, polished prose rather than raw speech. Preserve meaning, facts, names, "
    "timeline, and voice. Remove filler words, false starts, stutters, repetitions, "
    "and transcription artifacts. Do not add new information. Keep a similar length. "
    "Return only the revised paragraph." 
)

DEFAULT_USER_TEMPLATE = """Rewrite this paragraph:

{paragraph}
"""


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


def _iter_text_files(folder: Path, suffix: str) -> List[Path]:
    items: List[Path] = []
    for path in folder.rglob("*.txt"):
        if not path.is_file():
            continue
        if path.name.startswith("._"):
            continue
        if path.name.endswith(f"{suffix}.txt"):
            continue
        items.append(path)
    return sorted(items)


def _output_path(
    src: Path, input_dir: Path, suffix: str, output_dir: Optional[Path]
) -> Path:
    base = src.with_suffix("")
    name = f"{base.name}{suffix}.txt"
    if output_dir:
        relative = src.relative_to(input_dir)
        return output_dir / relative.parent / name
    return src.with_name(name)


def _split_paragraphs(text: str) -> List[str]:
    raw_parts = re.split(r"\n\s*\n+", text.strip())
    parts: List[str] = []
    for part in raw_parts:
        cleaned = re.sub(r"\s+", " ", part).strip()
        if cleaned:
            parts.append(cleaned)
    return parts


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


def _describe_error(exc: BaseException) -> str:
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        message = _extract_error_message(exc)
        if status:
            return f"{type(exc).__name__} (status {status}): {message}"
        return f"{type(exc).__name__}: {message}"
    return f"{type(exc).__name__}: {exc}"


def _chat_completion(
    client: AzureOpenAI,
    deployment: str,
    messages: List[dict],
    temperature: Optional[float],
    max_completion_tokens: int,
) -> object:
    params = {
        "model": deployment,
        "messages": messages,
    }
    if temperature is not None:
        params["temperature"] = temperature
    params["max_completion_tokens"] = max_completion_tokens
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
        if (
            getattr(exc, "status_code", None) == 400
            and "temperature" in message
        ):
            fallback = dict(params)
            fallback.pop("temperature", None)
            return client.chat.completions.create(**fallback)
        raise


def _load_prompt_file(path: Path) -> Tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    system_lines: List[str] = []
    user_lines: List[str] = []
    section: Optional[str] = None
    for line in text.splitlines():
        stripped = line.strip()
        upper = stripped.upper()
        if upper == "SYSTEM:":
            section = "system"
            continue
        if upper == "USER:":
            section = "user"
            continue
        if section == "system":
            system_lines.append(line)
        elif section == "user":
            user_lines.append(line)
    system_prompt = "\n".join(system_lines).strip() or DEFAULT_SYSTEM_PROMPT
    user_template = "\n".join(user_lines).strip() or DEFAULT_USER_TEMPLATE
    return system_prompt, user_template


def _rewrite_paragraph(
    client: AzureOpenAI,
    deployment: str,
    paragraph: str,
    system_prompt: str,
    user_template: str,
    temperature: float,
    max_completion_tokens: int,
    retry_count: int,
    retry_backoff_seconds: int,
    retry_max_seconds: int,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_template.format(paragraph=paragraph)},
    ]

    last_error: Optional[BaseException] = None
    for attempt in range(retry_count + 1):
        try:
            response = _chat_completion(
                client=client,
                deployment=deployment,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
            )
            content = response.choices[0].message.content
            if not content:
                return paragraph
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
            if attempt >= retry_count:
                break
            backoff = min(retry_max_seconds, retry_backoff_seconds * (2**attempt))
            print(f"Transient error ({type(exc).__name__}); retrying in {backoff}s", file=sys.stderr)
            time.sleep(backoff)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            break

    if last_error is not None:
        print(_describe_error(last_error), file=sys.stderr)
    raise SystemExit("Rewrite failed after retries.") from last_error


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rewrite transcript paragraphs into polished prose."
    )
    parser.add_argument(
        "--input",
        default=".",
        help="Folder containing transcript .txt files (default: current directory)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output folder (default: same folder as input file)",
    )
    parser.add_argument(
        "--suffix",
        default=".edited",
        help="Suffix for output files (default: .edited)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess even if output file exists",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of files to process (default: all)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Model temperature (default: {DEFAULT_TEMPERATURE})",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=DEFAULT_MAX_COMPLETION_TOKENS,
        help=f"Max completion tokens per paragraph (default: {DEFAULT_MAX_COMPLETION_TOKENS})",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="Override the default system prompt",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Path to a prompt file with SYSTEM: and USER: sections",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    input_dir = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve() if args.output else None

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
        print(f"No .txt files found in {input_dir}")
        return

    if args.limit is not None:
        files = files[: max(0, args.limit)]

    system_prompt = args.system_prompt or DEFAULT_SYSTEM_PROMPT
    user_template = DEFAULT_USER_TEMPLATE
    if args.prompt_file:
        prompt_path = Path(args.prompt_file).expanduser().resolve()
        if not prompt_path.is_file():
            raise SystemExit(f"Prompt file not found: {prompt_path}")
        system_prompt, user_template = _load_prompt_file(prompt_path)

    for idx, src in enumerate(files, start=1):
        out_file = _output_path(src, input_dir, args.suffix, output_dir)
        if out_file.exists() and not args.force:
            print(f"Skipping (already exists): {out_file}")
            continue

        text = src.read_text(encoding="utf-8")
        paragraphs = _split_paragraphs(text)
        if not paragraphs:
            print(f"Skipping (empty): {src}")
            continue

        print(f"[{idx}/{len(files)}] Editing {src.name} ({len(paragraphs)} paragraphs)")
        rewritten: List[str] = []
        for p_idx, paragraph in enumerate(paragraphs, start=1):
            print(f"  Paragraph {p_idx}/{len(paragraphs)}")
            rewritten.append(
                _rewrite_paragraph(
                    client=client,
                    deployment=deployment,
                    paragraph=paragraph,
                    system_prompt=system_prompt,
                    user_template=user_template,
                    temperature=args.temperature,
                    max_completion_tokens=args.max_completion_tokens,
                    retry_count=DEFAULT_RETRY_COUNT,
                    retry_backoff_seconds=DEFAULT_RETRY_BACKOFF_SECONDS,
                    retry_max_seconds=DEFAULT_RETRY_MAX_SECONDS,
                )
            )

        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text("\n\n".join(rewritten), encoding="utf-8")
        print(f"Wrote: {out_file}")


if __name__ == "__main__":
    main()
