"""Configuration for the Multimodal Visual QA System."""

import os
from pathlib import Path

# Model: LLaVA 1.5 7B (HuggingFace) — good balance of quality and size
# Alternatives: llava-hf/llava-1.5-13b-hf, llava-hf/llava-1.5-mistral-7b-hf
DEFAULT_MODEL_ID = os.getenv("VQA_MODEL_ID", "llava-hf/llava-1.5-7b-hf")

# Device: "auto" uses GPU if available, else CPU
DEVICE = os.getenv("VQA_DEVICE", "auto")

# Generation
MAX_NEW_TOKENS = int(os.getenv("VQA_MAX_NEW_TOKENS", "256"))
TEMPERATURE = float(os.getenv("VQA_TEMPERATURE", "0.7"))
DO_SAMPLE = True

# Optional: 4-bit quantization for low VRAM (e.g. 8GB GPU)
# Set VQA_LOAD_IN_4BIT=1 to enable
LOAD_IN_4BIT = os.getenv("VQA_LOAD_IN_4BIT", "0").strip().lower() in ("1", "true", "yes")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"  # For FAISS index (optional)
INDEX_PATH = DATA_DIR / "faiss_index"
