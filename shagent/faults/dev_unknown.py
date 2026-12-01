"""Development faults D1-D5 for the fault-agnostic layer (BUILD_PLAN section 14).

None of the agent's tools, prompts or repairs know these faults: they are only
used to develop and tune the *generic* signals (reference-profile diff, error
slices) and the hypothesis -> test -> generated-repair loop.

They are deliberately different from the held-out faults U1-U8, which are not
implemented here and are not used before the Week 5 benchmark. Grading the agent
on the faults it was tuned on would make the "unseen" numbers meaningless.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from shagent.data.contract import Contract
from shagent.faults.base import Dataset, GroundTruth, sample_ids
from shagent.faults.injectors import _rewrite_images


def _slice_ids(ds: Dataset, column: str, value, split: str = "train") -> np.ndarray:
    in_split = ds.items[ds.id_column].isin(ds.ids_in(split))
    hit = in_split & (ds.items[column].astype(str) == str(value))
    return ds.items.loc[hit, ds.id_column].to_numpy()


def dark_images(
    ds: Dataset,
    contract: Contract,
    rng,
    column: str = "usage",
    value: str = "Sports",
    factor: float = 0.45,
):
    """D1: one product line's photos come from a darker studio setup (train only)."""
    ds = ds.copy()
    ids = _slice_ids(ds, column, value)

    def darken(im, _):
        arr = np.asarray(im, dtype=np.float32) * factor
        return Image.fromarray(arr.clip(0, 255).astype(np.uint8))

    _rewrite_images(ds, ids, darken, "D1")
    return ds, GroundTruth(
        "D1_dark_images",
        {"column": column, "value": value, "factor": factor},
        rows=sorted(ids.tolist()),
        columns=["image"],
    )


def stale_default(
    ds: Dataset,
    contract: Contract,
    rng,
    column: str = "year",
    rate: float = 0.4,
    value: float = 2011.0,
):
    """D2: an upstream job fills a numeric field with a default for many train rows."""
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    ds.items.loc[ds.items[ds.id_column].isin(ids), column] = value
    return ds, GroundTruth(
        "D2_stale_default",
        {"column": column, "rate": rate, "value": value},
        rows=sorted(ids.tolist()),
        columns=[column],
    )


def truncated_text(
    ds: Dataset,
    contract: Contract,
    rng,
    column: str = "gender",
    value: str = "Women",
    keep_words: int = 2,
):
    """D3: a scraper change cuts the titles of one slice to their first words (train)."""
    ds = ds.copy()
    text = contract.modalities["text"].column
    ids = _slice_ids(ds, column, value)
    hit = ds.items[ds.id_column].isin(ids)
    ds.items.loc[hit, text] = ds.items.loc[hit, text].map(
        lambda t: " ".join(str(t).split()[:keep_words]) if isinstance(t, str) else t
    )
    return ds, GroundTruth(
        "D3_truncated_text",
        {"column": column, "value": value},
        rows=sorted(ids.tolist()),
        columns=["text"],
    )


def category_recode(
    ds: Dataset, contract: Contract, rng, column: str = "season", rate: float = 0.6
):
    """D4: a source system starts sending short upper-case codes ("Summer" -> "SUM")."""
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = ds.items[ds.id_column].isin(ids) & ds.items[column].notna()
    ds.items.loc[hit, column] = ds.items.loc[hit, column].map(lambda v: str(v)[:3].upper())
    return ds, GroundTruth(
        "D4_category_recode",
        {"column": column, "rate": rate},
        rows=sorted(ds.items.loc[hit, ds.id_column].tolist()),
        columns=[column],
    )


def slice_label_noise(
    ds: Dataset,
    contract: Contract,
    rng,
    column: str = "season",
    value: str = "Winter",
    rate: float = 0.4,
    group_column: str = "subCategory",
):
    """D5: one annotation batch (a slice) was labelled carelessly (train only)."""
    ds = ds.copy()
    target = contract.target.column
    ids = _slice_ids(ds, column, value)
    flip = set(sample_ids(ids, rate, rng).tolist())
    siblings: dict[str, list[str]] = {}
    if group_column in ds.items.columns:
        for members in ds.items.groupby(group_column)[target].unique():
            for c in members:
                siblings.setdefault(c, []).extend(m for m in members if m != c)
    classes = sorted(ds.items[target].unique())
    original = {}
    for i in ds.items.index[ds.items[ds.id_column].isin(flip)]:
        old = ds.items.at[i, target]
        options = siblings.get(old) or [c for c in classes if c != old]
        ds.items.at[i, target] = options[int(rng.integers(len(options)))]
        original[ds.items.at[i, ds.id_column]] = old
    return ds, GroundTruth(
        "D5_slice_label_noise",
        {"column": column, "value": value, "rate": rate},
        rows=sorted(original),
        columns=[target],
        details={"original_labels": original},
    )


DEV_FAULTS = {
    "D1": dark_images,
    "D2": stale_default,
    "D3": truncated_text,
    "D4": category_recode,
    "D5": slice_label_noise,
}
