"""A tiny synthetic fashion-like world shared by the fault and agent tests."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from shagent.data.contract import Contract
from shagent.data.splits import make_splits
from shagent.diagnostics import Context
from shagent.faults import Dataset

# 4 classes; Shirts/Tshirts and Casual/Sports Shoes share a parent category (for F1)
CLASSES = {
    "Shirts": ("Topwear", (200, 40, 40), "rect"),
    "Tshirts": ("Topwear", (40, 160, 40), "ellipse"),
    "Casual Shoes": ("Shoes", (40, 40, 200), "rect"),
    "Sports Shoes": ("Shoes", (200, 160, 40), "ellipse"),
}
N_PER_CLASS = 90


def _product_photo(colour, shape, rng) -> Image.Image:
    """60x80 product on a white background, like the real dataset."""
    im = Image.new("RGB", (60, 80), (255, 255, 255))
    d = ImageDraw.Draw(im)
    box = [12 + int(rng.integers(-3, 4)), 15 + int(rng.integers(-3, 4)), 48, 66]
    jitter = tuple(int(np.clip(c + rng.integers(-25, 25), 0, 255)) for c in colour)
    (d.rectangle if shape == "rect" else d.ellipse)(box, fill=jitter, outline=(20, 20, 20))
    for _ in range(6):  # texture so blur/noise change the image statistics
        x, y = int(rng.integers(16, 44)), int(rng.integers(20, 60))
        d.line([x, y, x + 6, y + int(rng.integers(-4, 5))], fill=(30, 30, 30), width=1)
    return im


def build_world(base):
    (base / "images").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for k, (cls, (parent, colour, shape)) in enumerate(CLASSES.items()):
        for j in range(N_PER_CLASS):
            item_id = 1000 * (k + 1) + j
            _product_photo(colour, shape, rng).save(base / f"images/{item_id}.jpg", quality=95)
            rows.append(
                {
                    "id": item_id,
                    "image_path": f"images/{item_id}.jpg",
                    "text": f"Brand{int(rng.integers(8))} {rng.choice(['Men', 'Women'])} "
                    f"{rng.choice(['Blue', 'Black', 'Red'])} style{k}{int(rng.integers(3))}",
                    "gender": rng.choice(["Men", "Women"]),
                    "baseColour": rng.choice(["Blue", "Black", "Red"]),
                    "usage": rng.choice(["Casual", "Sports"]),
                    "year": float(rng.integers(2011, 2018)),
                    "articleType": cls,
                    "subCategory": parent,
                }
            )
    items = pd.DataFrame(rows)
    contract = Contract.model_validate(
        {
            "name": "fashion-like",
            "id_column": "id",
            "target": {"column": "articleType"},
            "modalities": {"image": {"column": "image_path"}, "text": {"column": "text"}},
            "tabular": {"categorical": ["gender", "baseColour", "usage"], "numeric": ["year"]},
            "excluded_columns": [
                {"column": "subCategory", "reason": "parent of label"},
                {"column": "dup_group", "reason": "split grouping"},
            ],
            "max_null_fraction": {"default": 0.05, "text": 0.0, "image_path": 0.0},
        }
    )
    # same as the real pipeline: near-duplicate items are grouped so no group crosses splits
    from shagent.data.dedup import duplicate_groups

    groups = duplicate_groups(
        items["text"].str.lower().to_numpy(), [base / p for p in items["image_path"]]
    )
    items["dup_group"] = items["id"].to_numpy()[groups]
    splits = make_splits(items, "id", "articleType", group_column="dup_group")
    return Dataset(items, splits, base), contract, sorted(CLASSES)


def fake_image_encoder(paths):
    out = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((6, 8)), dtype=np.float32) / 255
        v = arr.reshape(-1)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(out)


def fake_text_encoder(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def context(ds, contract, classes) -> Context:
    from shagent.features.embed import embed_items

    emb = embed_items(
        ds.items,
        ds.base_dir,
        fake_image_encoder,
        fake_text_encoder,
        cache_root=ds.base_dir / "cache",
        model_tag="fake",
    )
    return Context(ds, contract, classes, emb)


def embed_fn(ds):
    return context(ds, None, None).embeddings


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("world"))
