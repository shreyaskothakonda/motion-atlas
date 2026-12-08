#!/usr/bin/env bash
# One-time: Python 3.12 venv with every library the auditor uses (needs uv + ffmpeg).
# Model weights (Demucs, beat_this, CLAP, Whisper, SAM 2, TransNetV2) download on
# first use into ~/.cache, about 3 GB in all (Kokoro TTS adds about 330 MB).
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: brew install uv"; exit 2; }
command -v ffmpeg >/dev/null || { echo "Install ffmpeg first: brew install ffmpeg"; exit 2; }
command -v espeak-ng >/dev/null || echo "note: Kokoro voice-over (atlas tts) needs espeak-ng: brew install espeak-ng"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "ready: $(pwd)/.venv/bin/python"
