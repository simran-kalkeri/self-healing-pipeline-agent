"""Held-out faults U1-U8 (BUILD_PLAN section 14.4): the final test of the unseen-fault layer.

These faults were written after Weeks 1-4 were finished. No diagnostic, prompt, repair,
threshold or skill was developed or tuned with them; they are only used by the Week 5
benchmark. Nothing outside this folder and the benchmark imports them.

Every fault changes train rows only (the locked test split is never touched), and all
randomness comes from ``rng``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image

from shagent.data.contract import Contract
from shagent.faults.base import Dataset, GroundTruth, sample_ids
from shagent.faults.injectors import _rewrite_images


def _train_rows(ds: Dataset, ids) -> pd.Series:
    return ds.items[ds.id_column].isin(ids)


def _siblings(ds: Dataset, target: str, group_column: str = "subCategory") -> dict:
    out: dict[str, list[str]] = {}
    if group_column in ds.items.columns:
        for members in ds.items.groupby(group_column)[target].unique():
            for c in members:
                out.setdefault(c, []).extend(m for m in members if m != c)
    return out


def unit_change(ds: Dataset, contract: Contract, rng, column: str = "year", rate: float = 0.5):
    """U1: a source stores the year with two digits (2012 -> 12)."""
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = _train_rows(ds, ids) & ds.items[column].notna()
    ds.items.loc[hit, column] = ds.items.loc[hit, column] - 2000
    return ds, GroundTruth(
        "U1_unit_change",
        {"column": column, "rate": rate},
        rows=sorted(ds.items.loc[hit, ds.id_column].tolist()),
        columns=[column],
    )


def swapped_columns(
    ds: Dataset,
    contract: Contract,
    rng,
    a: str = "baseColour",
    b: str = "season",
    rate: float = 0.5,
):
    """U2: an export job writes two categorical columns in the wrong order."""
    ds = ds.copy()
    if a not in ds.items.columns or b not in ds.items.columns:
        a, b = contract.tabular.categorical[:2]
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = _train_rows(ds, ids)
    va, vb = ds.items.loc[hit, a].copy(), ds.items.loc[hit, b].copy()
    ds.items.loc[hit, a], ds.items.loc[hit, b] = vb.to_numpy(), va.to_numpy()
    return ds, GroundTruth(
        "U2_swapped_columns",
        {"a": a, "b": b, "rate": rate},
        rows=sorted(ids.tolist()),
        columns=[a, b],
    )


def channel_swap(ds: Dataset, contract: Contract, rng, rate: float = 0.3):
    """U3: a decoder reads part of the photos as BGR instead of RGB."""
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)

    def bgr(im, _):
        return Image.fromarray(np.asarray(im)[:, :, ::-1].copy())

    _rewrite_images(ds, ids, bgr, "U3")
    return ds, GroundTruth(
        "U3_channel_swap", {"rate": rate}, rows=sorted(ids.tolist()), columns=["image"]
    )


SPANISH = {
    "men": "hombre",
    "women": "mujer",
    "boys": "niños",
    "girls": "niñas",
    "unisex": "unisex",
    "black": "negro",
    "white": "blanco",
    "blue": "azul",
    "navy": "marino",
    "red": "rojo",
    "green": "verde",
    "grey": "gris",
    "gray": "gris",
    "brown": "marrón",
    "pink": "rosa",
    "yellow": "amarillo",
    "purple": "morado",
    "orange": "naranja",
    "olive": "oliva",
    "maroon": "granate",
    "silver": "plateado",
    "gold": "dorado",
    "beige": "beige",
    "printed": "estampado",
    "striped": "rayas",
    "solid": "liso",
    "casual": "informal",
    "sports": "deportivo",
    "formal": "formal",
    "leather": "cuero",
    "cotton": "algodón",
    "and": "y",
    "with": "con",
    "for": "para",
    "pack": "paquete",
    "of": "de",
    "set": "juego",
    "round": "redondo",
    "neck": "cuello",
    "sleeve": "manga",
    "long": "largo",
    "short": "corto",
    "dark": "oscuro",
    "light": "claro",
    "check": "cuadros",
    "graphic": "gráfico",
    "logo": "logo",
}


def translated_text(ds: Dataset, contract: Contract, rng, class_name: str | None = None):
    """U4: one supplier's titles for one class arrive word-translated into Spanish."""
    ds = ds.copy()
    target, text = contract.target.column, contract.modalities["text"].column
    in_train = _train_rows(ds, ds.ids_in("train"))
    if class_name is None:  # the most frequent class in train
        class_name = ds.items.loc[in_train, target].value_counts().index[0]
    hit = in_train & (ds.items[target] == class_name) & ds.items[text].notna()

    def tr(t: str) -> str:
        return " ".join(SPANISH.get(w.lower(), w) for w in str(t).split())

    ds.items.loc[hit, text] = ds.items.loc[hit, text].map(tr)
    return ds, GroundTruth(
        "U4_translated_text",
        {"class_name": class_name},
        rows=sorted(ds.items.loc[hit, ds.id_column].tolist()),
        columns=["text"],
        classes=[class_name],
    )


def conflicting_duplicates(ds: Dataset, contract: Contract, rng, rate: float = 0.1):
    """U5: a second annotation pass is appended as new rows with different labels."""
    ds = ds.copy()
    target = contract.target.column
    src_ids = sample_ids(ds.ids_in("train"), rate, rng)
    src = ds.items[_train_rows(ds, src_ids)].copy()
    start = int(ds.items[ds.id_column].max()) + 1
    new_ids = np.arange(start, start + len(src))
    sib = _siblings(ds, target)
    classes = sorted(ds.items[target].unique())
    labels = []
    for old in src[target]:
        options = sib.get(old) or [c for c in classes if c != old]
        labels.append(options[int(rng.integers(len(options)))])
    source_of = dict(zip(new_ids.tolist(), src[ds.id_column].tolist(), strict=True))
    src[ds.id_column], src[target] = new_ids, labels
    ds.items = pd.concat([ds.items, src], ignore_index=True)
    ds.splits = pd.concat(
        [ds.splits, pd.DataFrame({ds.id_column: new_ids, "split": "train"})], ignore_index=True
    )
    return ds, GroundTruth(
        "U5_conflicting_duplicates",
        {"rate": rate},
        rows=sorted(source_of),
        columns=[target],
        details={"source_id": source_of},
    )


def shifted_label_ids(ds: Dataset, contract: Contract, rng, rate: float = 0.3):
    """U6: one ingestion batch decoded class ids with an off-by-one class table."""
    ds = ds.copy()
    target = contract.target.column
    classes = sorted(ds.items[target].unique())
    nxt = {c: classes[(i + 1) % len(classes)] for i, c in enumerate(classes)}
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = _train_rows(ds, ids)
    original = dict(zip(ds.items.loc[hit, ds.id_column], ds.items.loc[hit, target], strict=True))
    ds.items.loc[hit, target] = ds.items.loc[hit, target].map(nxt)
    return ds, GroundTruth(
        "U6_shifted_label_ids",
        {"rate": rate},
        rows=sorted(ids.tolist()),
        columns=[target],
        details={"original_labels": original},
    )


def time_offset(
    ds: Dataset, contract: Contract, rng, column: str = "year", rate: float = 0.5, offset: int = 5
):
    """U7: a timezone/epoch bug in one export shifts the time feature by a fixed offset."""
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = _train_rows(ds, ids) & ds.items[column].notna()
    ds.items.loc[hit, column] = ds.items.loc[hit, column] + offset
    return ds, GroundTruth(
        "U7_time_offset",
        {"column": column, "rate": rate, "offset": offset},
        rows=sorted(ds.items.loc[hit, ds.id_column].tolist()),
        columns=[column],
    )


PLACEHOLDERS = ("N/A", "lorem ipsum dolor sit amet", "-")


def placeholder_text(ds: Dataset, contract: Contract, rng, rate: float = 0.3):
    """U8: a CMS fills missing descriptions with placeholders instead of nulls."""
    ds = ds.copy()
    text = contract.modalities["text"].column
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    hit = _train_rows(ds, ids)
    ds.items.loc[hit, text] = [PLACEHOLDERS[int(i)] for i in rng.integers(3, size=hit.sum())]
    return ds, GroundTruth(
        "U8_placeholder_text", {"rate": rate}, rows=sorted(ids.tolist()), columns=["text"]
    )


HELDOUT_FAULTS = {
    "U1": unit_change,
    "U2": swapped_columns,
    "U3": channel_swap,
    "U4": translated_text,
    "U5": conflicting_duplicates,
    "U6": shifted_label_ids,
    "U7": time_offset,
    "U8": placeholder_text,
}
