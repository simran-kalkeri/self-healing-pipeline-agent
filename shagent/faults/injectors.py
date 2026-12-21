"""The known-fault bench, F1-F8 (BUILD_PLAN section 4).

Each injector: ``fn(ds, contract, rng, **params) -> (broken_dataset, GroundTruth)``.
Defaults are the "medium" severity used by the bench.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from PIL import Image

from shagent.data.contract import Contract
from shagent.faults import images as imgops
from shagent.faults.base import Dataset, GroundTruth, fault_dir, sample_ids

Injector = Callable[..., tuple[Dataset, GroundTruth]]


def _rewrite_images(ds: Dataset, ids, transform, folder: str) -> None:
    """Apply *transform(PIL image, id)* to the images of *ids*, saving copies under faults/."""
    rel_dir = fault_dir(ds, folder)
    idx = ds.items.index[ds.items[ds.id_column].isin(ids)]
    new_paths = {}
    for i in idx:
        item_id = ds.items.at[i, ds.id_column]
        with Image.open(ds.base_dir / ds.items.at[i, "image_path"]) as im:
            out = transform(im.convert("RGB"), item_id)
        rel = (rel_dir / f"{item_id}.jpg").as_posix()
        out.save(ds.base_dir / rel, format="JPEG", quality=95)
        new_paths[i] = rel
    ds.items.loc[list(new_paths), "image_path"] = pd.Series(new_paths)


# F1 ------------------------------------------------------------------------------------
def label_noise(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    rate: float = 0.2,
    mode: str = "confusable",
    group_column: str = "subCategory",
) -> tuple[Dataset, GroundTruth]:
    """Flip *rate* of train labels. "confusable" flips within the same parent category
    (Casual Shoes -> Sports Shoes), which is how real annotators make mistakes."""
    ds = ds.copy()
    target = contract.target.column
    classes = sorted(ds.items[target].unique())
    flip = set(sample_ids(ds.ids_in("train"), rate, rng).tolist())
    rows = ds.items.index[ds.items[ds.id_column].isin(flip)]

    siblings: dict[str, list[str]] = {}
    if mode == "confusable" and group_column in ds.items.columns:
        groups = ds.items.groupby(group_column)[target].unique()
        for members in groups:
            for c in members:
                siblings.setdefault(c, []).extend(m for m in members if m != c)

    original = {}
    for i in rows:
        old = ds.items.at[i, target]
        options = siblings.get(old) or [c for c in classes if c != old]
        ds.items.at[i, target] = options[int(rng.integers(len(options)))]
        original[ds.items.at[i, ds.id_column]] = old
    truth = GroundTruth(
        "F1_label_noise",
        {"rate": rate, "mode": mode},
        rows=sorted(original),
        columns=[target],
        details={"original_labels": original},
    )
    return ds, truth


# F2 ------------------------------------------------------------------------------------
def corrupt_images(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    rate: float = 0.25,
    kinds: tuple[str, ...] = ("blur", "noise", "jpeg", "blank"),
) -> tuple[Dataset, GroundTruth]:
    ds = ds.copy()
    ids = sample_ids(ds.ids_in("train"), rate, rng)
    kind_of = {i: kinds[int(rng.integers(len(kinds)))] for i in ids.tolist()}
    _rewrite_images(ds, ids, lambda im, i: imgops.CORRUPTIONS[kind_of[i]](im, rng), "F2")
    truth = GroundTruth(
        "F2_corrupt_images",
        {"rate": rate, "kinds": list(kinds)},
        rows=sorted(kind_of),
        columns=["image"],
        details={"kind": kind_of},
    )
    return ds, truth


# F3 ------------------------------------------------------------------------------------
def missing_modality(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    modality: str = "text",
    rate: float = 0.4,
    splits: tuple[str, ...] = ("train", "val"),
) -> tuple[Dataset, GroundTruth]:
    """Blank out one modality for *rate* of rows (an upstream join or scraper failure)."""
    ds = ds.copy()
    column = contract.modalities[modality].column
    ids = np.concatenate([sample_ids(ds.ids_in(s), rate, rng) for s in splits])
    mask = ds.items[ds.id_column].isin(ids)
    ds.items[column] = ds.items[column].astype(object)
    ds.items.loc[mask, column] = None
    truth = GroundTruth(
        "F3_missing_modality",
        {"modality": modality, "rate": rate, "splits": list(splits)},
        rows=sorted(ids.tolist()),
        columns=[modality],
    )
    return ds, truth


# F4 ------------------------------------------------------------------------------------
def class_imbalance(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    n_classes: int = 3,
    keep: float = 0.05,
) -> tuple[Dataset, GroundTruth]:
    """Keep only *keep* of the train rows of *n_classes* mid-frequency classes."""
    ds = ds.copy()
    target = contract.target.column
    split = ds.split_of()
    counts = ds.items.loc[split == "train", target].value_counts()
    middle = counts.index[len(counts) // 4 : 3 * len(counts) // 4].tolist()
    victims = sorted(rng.choice(middle, size=n_classes, replace=False).tolist())

    dropped = []
    for c in victims:
        ids = ds.items.loc[(split == "train") & (ds.items[target] == c), ds.id_column].to_numpy()
        dropped += sample_ids(ids, 1 - keep, rng).tolist()
    ds.items = ds.items[~ds.items[ds.id_column].isin(dropped)].reset_index(drop=True)
    ds.splits = ds.splits[~ds.splits[ds.id_column].isin(dropped)].reset_index(drop=True)
    truth = GroundTruth(
        "F4_class_imbalance",
        {"n_classes": n_classes, "keep": keep},
        rows=sorted(dropped),
        columns=[target],
        classes=victims,
    )
    return ds, truth


# F5 ------------------------------------------------------------------------------------
def leakage(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    rate: float = 0.1,
    near_fraction: float = 0.5,
) -> tuple[Dataset, GroundTruth]:
    """Copy *rate* of val rows into train under new ids: half exact copies, half re-saved
    near-duplicates. Validation scores become optimistic and model selection is biased."""
    ds = ds.copy()
    src_ids = sample_ids(ds.ids_in("val"), rate, rng)
    src = ds.items[ds.items[ds.id_column].isin(src_ids)].copy()
    start = int(ds.items[ds.id_column].max()) + 1
    new_ids = np.arange(start, start + len(src))
    source_of = dict(zip(new_ids.tolist(), src[ds.id_column].tolist(), strict=True))
    src[ds.id_column] = new_ids
    near = set(sample_ids(new_ids, near_fraction, rng).tolist())

    ds.items = pd.concat([ds.items, src], ignore_index=True)
    _rewrite_images(ds, list(near), lambda im, _i: imgops.near_duplicate(im, rng), "F5")
    ds.splits = pd.concat(
        [ds.splits, pd.DataFrame({ds.id_column: new_ids, "split": "train"})], ignore_index=True
    )
    truth = GroundTruth(
        "F5_leakage",
        {"rate": rate, "near_fraction": near_fraction},
        rows=sorted(source_of),
        columns=["image", "text"],
        details={"source_id": source_of, "near_duplicate_ids": sorted(near)},
    )
    return ds, truth


# F6 ------------------------------------------------------------------------------------
def distribution_shift(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    kind: str = "subpopulation",
    column: str = "gender",
    value: str = "Women",
    drop: float = 0.9,
    rate: float = 0.5,
) -> tuple[Dataset, GroundTruth]:
    """Make train differ from the data the model will serve (val/test).

    - "subpopulation": drop *drop* of train rows where *column* == *value*
      (e.g. a scrape that mostly missed the women's catalogue);
    - "colour_cast": warm colour cast on *rate* of train images (a new camera setup).
    """
    ds = ds.copy()
    train_ids = ds.ids_in("train")
    if kind == "subpopulation":
        in_train = ds.items[ds.id_column].isin(train_ids)
        ids = ds.items.loc[in_train & (ds.items[column] == value), ds.id_column].to_numpy()
        dropped = sample_ids(ids, drop, rng)
        ds.items = ds.items[~ds.items[ds.id_column].isin(dropped)].reset_index(drop=True)
        ds.splits = ds.splits[~ds.splits[ds.id_column].isin(dropped)].reset_index(drop=True)
        truth = GroundTruth(
            "F6_distribution_shift",
            {"kind": kind, "column": column, "value": value, "drop": drop},
            rows=sorted(dropped.tolist()),
            columns=[column],
        )
    elif kind == "colour_cast":
        ids = sample_ids(train_ids, rate, rng)
        _rewrite_images(ds, ids, lambda im, _i: imgops.colour_cast(im), "F6")
        truth = GroundTruth(
            "F6_distribution_shift",
            {"kind": kind, "rate": rate},
            rows=sorted(ids.tolist()),
            columns=["image"],
        )
    else:
        raise ValueError(f"unknown shift kind {kind!r}")
    return ds, truth


# F7 ------------------------------------------------------------------------------------
def schema_break(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    kind: str = "rename",
    column: str = "baseColour",
    new_name: str | None = None,
) -> tuple[Dataset, GroundTruth]:
    """An upstream export changes: a column is renamed, retyped, or emptied."""
    ds = ds.copy()
    params = {"kind": kind, "column": column}
    if kind == "rename":
        new_name = new_name or ("base_colour" if column == "baseColour" else f"{column}_v2")
        ds.items = ds.items.rename(columns={column: new_name})
        params["new_name"] = new_name
    elif kind == "type":
        s = ds.items[column]
        as_text = s.map(lambda v: "unknown" if pd.isna(v) else f"{v}").astype(object)
        unknown = sample_ids(ds.items.index.to_numpy(), 0.05, rng)
        as_text.loc[unknown] = "unknown"
        ds.items[column] = as_text
    elif kind == "null":
        ds.items[column] = None
    else:
        raise ValueError(f"unknown schema break {kind!r}")
    truth = GroundTruth(
        "F7_schema_break", params, rows=ds.items[ds.id_column].tolist(), columns=[column]
    )
    return ds, truth


# F8 ------------------------------------------------------------------------------------
def spurious_shortcut(
    ds: Dataset,
    contract: Contract,
    rng: np.random.Generator,
    kind: str = "tabular",
    column: str = "usage",
    strength: float = 0.9,
    n_classes: int = 6,
) -> tuple[Dataset, GroundTruth]:
    """A feature that predicts the label in train only.

    - "tabular": *column* is overwritten with a per-class code for *strength* of train rows
      (a leaked internal field); val/test keep the real values.
    - "image": a class-coloured corner watermark on *strength* of train images of
      *n_classes* classes (a supplier stamping its photos).
    """
    ds = ds.copy()
    target = contract.target.column
    classes = sorted(ds.items[target].unique())
    train_ids = ds.ids_in("train")
    chosen = sample_ids(train_ids, strength, rng)
    if kind == "tabular":
        mask = ds.items[ds.id_column].isin(chosen)
        codes = ds.items.loc[mask, target].map({c: f"code_{i:02d}" for i, c in enumerate(classes)})
        ds.items[column] = ds.items[column].astype(object)
        ds.items.loc[mask, column] = codes
        truth = GroundTruth(
            "F8_spurious_shortcut",
            {"kind": kind, "column": column, "strength": strength},
            rows=sorted(chosen.tolist()),
            columns=[column],
        )
    elif kind == "image":
        victims = sorted(rng.choice(classes, size=n_classes, replace=False).tolist())
        label_of = ds.items.set_index(ds.id_column)[target]
        ids = [i for i in chosen.tolist() if label_of[i] in victims]
        colour = {c: imgops.class_colour(classes.index(c)) for c in victims}
        _rewrite_images(ds, ids, lambda im, i: imgops.watermark(im, colour[label_of[i]]), "F8")
        truth = GroundTruth(
            "F8_spurious_shortcut",
            {"kind": kind, "strength": strength, "n_classes": n_classes},
            rows=sorted(ids),
            columns=["image"],
            classes=victims,
        )
    else:
        raise ValueError(f"unknown shortcut kind {kind!r}")
    return ds, truth


FAULTS: dict[str, Injector] = {
    "F1": label_noise,
    "F2": corrupt_images,
    "F3": missing_modality,
    "F4": class_imbalance,
    "F5": leakage,
    "F6": distribution_shift,
    "F7": schema_break,
    "F8": spurious_shortcut,
}


def inject(code: str, ds: Dataset, contract: Contract, seed: int = 0, **params):
    from shagent.faults.dev_unknown import DEV_FAULTS  # D1-D5: development-only faults

    registry = FAULTS | DEV_FAULTS
    if code.startswith("U"):  # held-out faults: loaded only when a benchmark asks for one
        from shagent.faults.heldout import HELDOUT_FAULTS

        registry = registry | HELDOUT_FAULTS
    if code not in registry:
        raise KeyError(f"unknown fault {code!r}; known: {sorted(registry)}")
    return registry[code](ds, contract, np.random.default_rng(seed), **params)
