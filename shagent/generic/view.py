"""A per-row "view" of a dataset in plain, fault-agnostic features.

Every modality is reduced to a few interpretable columns (text length, share of
unknown words, image brightness, colour, sharpness, size, ...). The reference
profile, the error-slice scan and the hypothesis tests all work on this view, so
none of them needs to know what kind of fault to look for.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from shagent.data.contract import Contract
from shagent.diagnostics.pixels import stats_table
from shagent.faults.base import Dataset

IMAGE_VIEW = {
    "brightness": "image_brightness",
    "std": "image_contrast",
    "r": "image_r",
    "g": "image_g",
    "b": "image_b",
    "saturation": "image_saturation",
    "log_lap_var": "image_sharpness",
    "flat_noise": "image_noise",
    "blockiness": "image_blockiness",
    "corner_dev": "image_corner",
    "width": "image_width",
    "height": "image_height",
}
_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text) -> list[str]:
    return _TOKEN.findall(text.lower()) if isinstance(text, str) else []


def base_column(view_column: str) -> str:
    """Which raw column / modality a view column describes."""
    for prefix in ("text_", "image_"):
        if view_column.startswith(prefix):
            return prefix[:-1]
    return view_column


def build_view(
    ds: Dataset, contract: Contract, vocab: set[str] | None = None, rows: np.ndarray | None = None
) -> pd.DataFrame:
    """One row per item (optionally only the boolean mask *rows*), indexed by id."""
    items = ds.items if rows is None else ds.items[rows]
    out = pd.DataFrame(index=pd.Index(items[ds.id_column].to_numpy(), name="id"))
    out["split"] = ds.split_of().loc[items.index].to_numpy()
    out["label"] = items[contract.target.column].astype(str).to_numpy()
    for col in contract.tabular.categorical:
        if col in items.columns:
            out[col] = (
                items[col]
                .astype(object)
                .where(items[col].notna(), "__null__")
                .astype(str)
                .to_numpy()
            )
    for col in contract.tabular.numeric:
        if col in items.columns:
            out[col] = pd.to_numeric(items[col], errors="coerce").to_numpy()

    text_col = contract.modalities["text"].column
    if text_col in items.columns:
        text = items[text_col]
        present = text.map(lambda t: isinstance(t, str) and bool(t.strip()))
        out["text_missing"] = (~present).astype(float).to_numpy()
        toks = text.map(tokens)
        out["text_words"] = toks.map(len).astype(float).to_numpy()
        out["text_chars"] = (
            text.map(lambda t: len(t) if isinstance(t, str) else 0).astype(float).to_numpy()
        )
        out["text_nonascii"] = text.map(_share(lambda c: ord(c) > 127)).to_numpy()
        out["text_digits"] = text.map(_share(str.isdigit)).to_numpy()
        out["text_upper"] = text.map(_share(str.isupper)).to_numpy()
        if vocab:
            out["text_oov"] = toks.map(
                lambda ts: float(np.mean([t not in vocab for t in ts])) if ts else np.nan
            ).to_numpy()

    img_col = contract.modalities["image"].column
    if img_col in items.columns:
        stats = stats_table(ds.base_dir, items[img_col])
        out["image_missing"] = stats["std"].isna().astype(float).to_numpy()
        for src, dst in IMAGE_VIEW.items():
            out[dst] = stats[src].to_numpy()
    return out


def _share(pred):
    def f(t):
        if not isinstance(t, str) or not t:
            return np.nan
        chars = [c for c in t if not c.isspace()]
        return float(np.mean([pred(c) for c in chars])) if chars else np.nan

    return f


def numeric_columns(view: pd.DataFrame) -> list[str]:
    return [
        c
        for c in view.columns
        if c not in ("split", "label") and pd.api.types.is_numeric_dtype(view[c])
    ]


def categorical_columns(view: pd.DataFrame) -> list[str]:
    return [c for c in view.columns if c != "split" and not pd.api.types.is_numeric_dtype(view[c])]
