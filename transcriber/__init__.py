"""Local interview transcriber: who said what, with "Me" identified by voice."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "transcripts"
# Your original recordings. The app only ever reads from here.
RECORDINGS_DIR = ROOT / "voice_recordings"
# Optional: names and terms to help the speech model, used when --vocab is not given.
VOCABULARY_PATH = ROOT / "vocabulary.txt"

# Keep every downloaded model inside the project so it is easy to find and delete.
# Must be set before huggingface_hub is imported anywhere.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
