"""Project paths and global settings."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SHAGENT_DATA_DIR", ROOT / "data"))

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"

CONTRACT_PATH = ROOT / "shagent" / "data" / "contract.yaml"
ITEMS_PATH = PROCESSED_DIR / "items.parquet"
SPLITS_PATH = PROCESSED_DIR / "splits.parquet"
SPLITS_LOCK_PATH = PROCESSED_DIR / "splits.lock.json"

# Hugging Face mirror of "Fashion Product Images (Small)", pinned for reproducibility.
HF_DATASET = "ashraq/fashion-product-images-small"
HF_REVISION = "3859c76db2f6f3d3b9a3863345e3ccdbff75879d"

# Embedding model (open_clip). ViT-B-32 is small enough for CPU.
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

SEED = 42
SPLIT_FRACTIONS = {"train": 0.6, "val": 0.2, "test": 0.2}
