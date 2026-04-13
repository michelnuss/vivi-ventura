# Vivi Ventura — Speech-to-Book Pipeline

> Turn recorded conversations, interviews, or lectures into a polished, chapter-organized book — complete with an AI-narrated audiobook — using Azure OpenAI and Azure Speech.

---

## What It Does

```
MP4 recordings
      │
      ▼
 book.py  ──── Azure Whisper ────▶  raw transcripts (.txt)
      │
      ▼
 edit_paragraphs.py ── GPT-4o ──▶  polished prose (.edited.txt)
      │
      ▼
 organize_chapters.py ── GPT-4o ▶  chapter drafts + chapters.json
      │
      ▼
 audiobook/pipeline.py ─ Azure TTS ▶  chapter audio (.mp3)
```

1. **Transcribe** — `book.py` walks a folder of `.mp4`/`.m4v` files, extracts audio with `ffmpeg`, and sends it to your Azure OpenAI Whisper deployment. Large files are automatically split into chunks and the transcripts are stitched back together.
2. **Edit** — `edit_paragraphs.py` sends every paragraph through a GPT-4o chat model that removes filler words, false starts, and transcription artifacts while preserving the original meaning, voice, and facts.
3. **Organize into chapters** — `organize_chapters.py` reads all edited transcripts, generates per-paragraph metadata (summary, tags, narrative stage), builds a chapter outline, assigns paragraphs to chapters, and writes ready-to-read chapter files.
4. **Generate audiobook** — the `audiobook/` package converts each chapter into narrated MP3 audio via Azure Speech Text-to-Speech, with configurable voice, speed, and pause timing.

---

## Requirements

| Tool | Version |
|---|---|
| Python | 3.9 + |
| ffmpeg + ffprobe | any recent |
| Azure OpenAI resource | Whisper + GPT-4o deployments |
| Azure Speech resource | Standard tier |

```bash
pip install openai python-dotenv azure-cognitiveservices-speech
```

---

## Setup

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/vivi-ventura.git
cd vivi-ventura

# 2. Configure credentials
cp .env.example .env
# edit .env with your Azure keys
```

See [`.env.example`](.env.example) for all available options.

---

## Usage

### Step 1 — Transcribe recordings

```bash
python3 book.py \
  --input  /path/to/recordings \
  --output /path/to/transcripts \
  --language en                  # optional: improves accuracy
```

Flags:

| Flag | Default | Description |
|---|---|---|
| `--input` | `.` | Folder with `.mp4` / `.m4v` files |
| `--output` | same as input | Where to write `.txt` transcripts |
| `--limit N` | prompt | Transcribe only N files this run |
| `--workers N` | `1` | Parallel workers |
| `--force` | off | Re-transcribe already-done files |
| `--segment-seconds N` | `1800` | Chunk size before splitting |

---

### Step 2 — Polish the prose

```bash
python3 edit_paragraphs.py \
  --input  /path/to/transcripts \
  --output /path/to/edited
```

Flags:

| Flag | Default | Description |
|---|---|---|
| `--input` | `.` | Folder with `.txt` transcripts |
| `--suffix` | `.edited` | Output file suffix |
| `--prompt-file` | built-in | Custom `SYSTEM:` / `USER:` prompt file |
| `--temperature` | `0.2` | GPT temperature |
| `--force` | off | Rewrite already-edited files |

Two example prompts are included: [`o4_paragraph_prompt.txt`](o4_paragraph_prompt.txt) and [`o4_paragraph_prompt.edited.txt`](o4_paragraph_prompt.edited.txt).

---

### Step 3 — Organize into chapters

```bash
python3 organize_chapters.py \
  --input   /path/to/edited \
  --chapters 12
```

Flags:

| Flag | Default | Description |
|---|---|---|
| `--input` | `.` | Folder with `*.edited.txt` files |
| `--chapters N` | `10` | Number of chapters to generate |
| `--work-dir` | `<input>/book_build` | Intermediate & output files |
| `--force` | off | Rebuild metadata from scratch |
| `--generate-audio` | off | Also produce chapter audio |

Output inside `book_build/`:

```
book_build/
├── metadata.jsonl          # per-paragraph metadata
├── outline.json            # chapter structure
├── assignments.jsonl       # paragraph → chapter mapping
└── chapters/
    ├── chapters.json       # chapter index
    ├── Chapter_01_*.txt
    └── ...
```

---

### Step 4 — Generate audiobook (standalone)

```bash
python3 -m audiobook.generate_audio \
  --chapters-dir book_build/chapters \
  --output       book_build/audiobook/output \
  --voice        en-US-JennyNeural \
  --rate         "-8%"
```

Or combine with Step 3:

```bash
python3 organize_chapters.py \
  --input /path/to/edited \
  --generate-audio \
  --audio-voice en-US-AriaNeural \
  --audio-rate  "-5%"
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```env
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://YOUR_RESOURCE.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT_NAME=whisper
AZURE_OPENAI_CHAT_DEPLOYMENT_NAME=gpt-4o
AZURE_SPEECH_KEY=...
AZURE_SPEECH_REGION=eastus
AZURE_TTS_VOICE=en-US-JennyNeural   # optional
```

---

## Project Structure

```
vivi-ventura/
├── book.py                     # Step 1: transcription
├── edit_paragraphs.py          # Step 2: prose editing
├── organize_chapters.py        # Step 3: chapter organization
├── o4_paragraph_prompt.txt     # Example editor prompt
├── audiobook/
│   ├── __init__.py
│   ├── config.py               # TTS config dataclass
│   ├── azure_tts_client.py     # Azure Speech SDK wrapper
│   ├── ssml_builder.py         # SSML generation
│   ├── chapter_loader.py       # Multi-format chapter loader
│   ├── pipeline.py             # End-to-end audiobook pipeline
│   ├── generate_audio.py       # CLI entry point
│   └── examples/
│       └── sample_chapters/    # Sample input for quick tests
├── .env.example                # Credentials template
└── .gitignore
```

---

## License

MIT
