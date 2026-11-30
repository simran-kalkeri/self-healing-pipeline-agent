"""Tiny synthetic multimodal dataset so tests never need the network or CLIP."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from world import world  # noqa: F401 (fashion-like world for fault and agent tests)

from shagent.data.contract import Contract

CLASSES = ["Shirts", "Shoes", "Watches"]
COLOURS = {"Shirts": (200, 30, 30), "Shoes": (30, 200, 30), "Watches": (30, 30, 200)}


def _jpeg(rgb, rng) -> bytes:
    arr = np.clip(np.array(rgb) + rng.integers(-20, 20, size=(16, 16, 3)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(arr.astype("uint8")).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def contract() -> Contract:
    return Contract.model_validate(
        {
            "name": "tiny",
            "id_column": "id",
            "target": {"column": "articleType", "task": "multiclass", "top_k_classes": 3},
            "modalities": {"image": {"column": "image_path"}, "text": {"column": "text"}},
            "tabular": {"categorical": ["gender", "season"], "numeric": ["year"]},
            "excluded_columns": [{"column": "masterCategory", "reason": "leak"}],
            "max_null_fraction": {"default": 0.2, "text": 0.0, "image_path": 0.0},
        }
    )


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """Looks like the Hugging Face parquet: image struct, productDisplayName, extra class."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(90):
        label = CLASSES[i % 3]
        rows.append(
            {
                "id": 1000 + i,
                "gender": rng.choice(["Men", "Women"]),
                "masterCategory": "Apparel",
                "subCategory": "Topwear",
                "articleType": label,
                "baseColour": "Blue",
                "season": rng.choice(["Summer", "Winter", None], p=[0.45, 0.45, 0.1]),
                "year": float(rng.integers(2010, 2018)),
                "usage": "Casual",
                "productDisplayName": f"Brand {label} item {i}",
                "image": {"bytes": _jpeg(COLOURS[label], rng), "path": None},
            }
        )
    for i in range(3):  # a rare 4th class that top_k_classes=3 must drop
        rows.append({**rows[0], "id": 5000 + i, "articleType": "Rare", "productDisplayName": "x"})
    return pd.DataFrame(rows)


@pytest.fixture
def prepared(tmp_path, raw_frame, contract):
    from shagent.data.prepare import prepare

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_frame.to_parquet(raw_dir / "train-00000.parquet", index=False)
    processed = tmp_path / "processed"
    items = prepare(raw_dir=raw_dir, processed_dir=processed, contract=contract)
    return items, processed


def fake_image_encoder(paths):
    """Mean colour of each image, padded to 8 dims: enough signal to classify."""
    out = []
    for p in paths:
        with Image.open(p) as im:
            mean = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) / 255
        out.append(np.concatenate([mean, np.zeros(5, dtype=np.float32)]))
    return np.stack(out)


def fake_text_encoder(texts):
    rows = [[float(c in t) for c in CLASSES] + [len(t) / 50] for t in texts]
    return np.asarray(rows, dtype=np.float32)
