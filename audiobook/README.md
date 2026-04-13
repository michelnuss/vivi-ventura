# Audiobook Generation

This folder contains Azure Speech Text-to-Speech modules for chapter narration.

## Required environment variables

- `AZURE_SPEECH_KEY`
- `AZURE_SPEECH_REGION`
- `AZURE_TTS_VOICE` (optional, default: `en-US-JennyNeural`)

## Run from chapter organization pipeline

```bash
python3 organize_chapters.py --input . --generate-audio
```

Audio files are written to `book_build/audiobook/output` by default.

## Simple one-chapter test run

```bash
python3 -m audiobook.generate_audio \
  --chapters-dir audiobook/examples/sample_chapters \
  --output audiobook/examples/output_audio \
  --limit 1
```
