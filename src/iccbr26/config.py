"""Project-wide paths and constants."""

from pathlib import Path

# Project root is two levels up from src/iccbr26/config.py
PROJECT_ROOT = Path(__file__).parents[2]

MODELS_DIR  = PROJECT_ROOT / "models"
IMAGES_DIR  = PROJECT_ROOT / "images"
RESULTS_DIR = PROJECT_ROOT / "results"

for _dir in (MODELS_DIR, IMAGES_DIR, RESULTS_DIR):
    _dir.mkdir(exist_ok=True)
