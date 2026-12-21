"""Turn a confirmed upload into the ``Dataset`` + ``Contract`` that the agent works on."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from shagent.data.contract import Contract
from shagent.data.dedup import duplicate_groups
from shagent.data.splits import _ids_hash, make_splits
from shagent.faults.base import Dataset
from shagent.uploads.ingest import Limits, UploadError
from shagent.uploads.propose import MAX_CLASSES, MIN_CLASS_ROWS, Proposal

ID, IMAGE, TEXT, GROUP = "row_id", "image_path", "text", "dup_group"
SEED = 42


@dataclass
class Built:
    ds: Dataset
    contract: Contract
    classes: list[str]
    test_hash: str
    notes: list[str] = field(default_factory=list)  # shown to the user and in the report


def check_proposal(p: Proposal, columns) -> None:
    cols = set(columns)
    if not p.target:
        raise UploadError("choose the target column")
    if p.task not in ("binary", "multiclass"):
        raise UploadError("only binary and multiclass classification are supported")
    named = [p.target, p.id_column, p.image_column, p.text_column, p.time_column]
    named += p.categorical + p.numeric
    missing = sorted({c for c in named if c} - cols)
    if missing:
        raise UploadError(f"columns not in the table: {missing[:5]}")
    features = [c for c in (p.image_column, p.text_column, *p.categorical, *p.numeric) if c]
    if p.target in features:
        raise UploadError("the target cannot also be a feature")
    if len(features) != len(set(features)):
        raise UploadError("a column is used as a feature twice")
    if not features:
        raise UploadError("choose at least one feature column")


def build(
    df: pd.DataFrame,
    p: Proposal,
    base_dir: Path,
    image_names: dict[str, str] | None = None,
    holdout: pd.DataFrame | None = None,
    limits: Limits = Limits(),  # noqa: B008
    seed: int = SEED,
) -> Built:
    """*image_names* maps archive names to files in ``base_dir/images``."""
    check_proposal(p, df.columns)
    notes: list[str] = []
    df = df.reset_index(drop=True)
    if holdout is not None:
        gone = [c for c in df.columns if c not in holdout.columns]
        if gone:
            raise UploadError(f"the holdout table has no column {gone[:5]}")
        if len(holdout) < 50:
            raise UploadError("the holdout table needs at least 50 rows")
        df = pd.concat([df.assign(__test__=False), holdout[df.columns].assign(__test__=True)])
        df = df.reset_index(drop=True)
    else:
        df["__test__"] = False

    # labels
    null = df[p.target].isna()
    if null.any():
        notes.append(f"{int(null.sum())} rows without a label were left out")
        df = df[~null]
    y = df[p.target]
    if pd.api.types.is_float_dtype(y) and (y == y.round()).all():
        y = y.astype(int)  # 1.0 -> 1
    y = y.astype(str).str.strip()
    counts = y[~df["__test__"]].value_counts()
    if len(counts) > MAX_CLASSES and (counts < MIN_CLASS_ROWS).mean() > 0.5:
        raise UploadError(f"{p.target!r} has {len(counts)} values: this looks like regression, "
                          "which is not supported")  # fmt: skip
    rare = counts[counts < MIN_CLASS_ROWS].index
    drop = y.isin(rare) | ~y.isin(counts.index)
    if drop.any():
        notes.append(f"{int(drop.sum())} rows of {y[drop].nunique()} classes with fewer than "
                     f"{MIN_CLASS_ROWS} rows were left out: "
                     f"{sorted(y[drop].unique())[:5]}")  # fmt: skip
        df, y = df[~drop], y[~drop]
    classes = sorted(y.unique())
    if len(classes) < 2:
        raise UploadError(f"{p.target!r} needs two or more classes with at least "
                          f"{MIN_CLASS_ROWS} rows each")  # fmt: skip
    share = y[~df["__test__"]].value_counts(normalize=True)
    if share.iloc[0] > 10 * share.iloc[-1]:
        notes.append(f"the classes are uneven: {share.index[0]!r} has {share.iloc[0]:.1%} of the "
                     f"rows, {share.index[-1]!r} {share.iloc[-1]:.2%}. Macro-F1 counts every class "
                     "equally, so rare classes weigh as much as common ones")  # fmt: skip
    if len(classes) > MAX_CLASSES:
        raise UploadError(f"{len(classes)} classes; the limit is {MAX_CLASSES}")
    df = df.assign(**{p.target: y})

    if len(df) > limits.rows:  # diagnose on a sample, and say so
        rng = np.random.default_rng(seed)
        keep = np.zeros(len(df), dtype=bool)
        for idx in df.groupby([p.target, "__test__"]).indices.values():
            k = max(min(len(idx), MIN_CLASS_ROWS), round(limits.rows * len(idx) / len(df)))
            keep[rng.choice(idx, k, replace=False)] = True
        notes.append(f"the run used a stratified sample of {int(keep.sum()):,} of {len(df):,} rows")
        df = df[keep]
    df = df.reset_index(drop=True)

    items = pd.DataFrame(index=df.index)
    if p.id_column and not df[p.id_column].duplicated().any() and df[p.id_column].notna().all():
        items[ID] = df[p.id_column].astype(str)
    else:
        if p.id_column:
            notes.append(f"{p.id_column!r} is not unique, so rows were numbered instead")
        items[ID] = np.arange(len(df))
    items[IMAGE] = _images(df, p, image_names, notes)
    items[TEXT] = _text(df, p)
    taken = {ID, IMAGE, TEXT, GROUP}
    clash = sorted(taken & {p.target, *p.categorical, *p.numeric})
    if clash:
        raise UploadError(f"please rename these columns, the service uses the names: {clash}")
    for c in (*p.categorical, *p.numeric, p.target):
        items[c] = df[c]
    for c in p.categorical:  # one type per column, or parquet and the encoder disagree
        items[c] = items[c].astype(object).where(items[c].notna(), None)
        items[c] = items[c].map(lambda v: v if v is None else str(v))
    for c in p.numeric:
        if pd.api.types.is_numeric_dtype(items[c]):
            items[c] = items[c].astype(float).replace([np.inf, -np.inf], np.nan)

    limit = {"default": 0.05}
    for c in (*p.categorical, *p.numeric):
        frac = float(items[c].isna().mean())
        if 0.04 < frac <= 0.5:  # accepted as normal for this data; above that it is a fault
            limit[c] = round(min(1.25 * frac + 0.01, 0.6), 4)
    limit[IMAGE] = 0.02 if p.image_column else 1.0
    limit[TEXT] = 0.02 if p.text_column else 1.0
    contract = Contract.model_validate(
        {
            "name": "upload",
            "id_column": ID,
            "target": {"column": p.target, "task": p.task},
            "modalities": {"image": {"column": IMAGE}, "text": {"column": TEXT}},
            "tabular": {"categorical": p.categorical, "numeric": p.numeric},
            "excluded_columns": [{"column": GROUP, "reason": "duplicate group for splitting"}],
            "max_null_fraction": limit,
        }
    )
    splits = _split(df, items, p, base_dir, notes, seed)
    ds = Dataset(items, splits, base_dir, ID)
    return Built(ds, contract, classes, _ids_hash(ds.ids_in("test")), notes)


def _images(df, p: Proposal, names, notes) -> pd.Series:
    if not p.image_column:
        return pd.Series(None, index=df.index, dtype=object)
    if not names:
        raise UploadError("an image column is chosen but no image ZIP was uploaded")
    by_base: dict[str, str | None] = {}
    for full, stored in names.items():  # allow "a.jpg" for "photos/a.jpg" when unambiguous
        base = full.rsplit("/", 1)[-1]
        by_base[base] = None if base in by_base else stored

    def find(v):
        if not isinstance(v, str) or not v.strip():
            return None
        key = v.strip().replace("\\", "/").removeprefix("./")
        hit = names.get(key) or by_base.get(key.rsplit("/", 1)[-1])
        return f"images/{hit}" if hit else None

    out = df[p.image_column].map(find).astype(object)
    out = out.where(out.notna(), None)
    missing = float(out.isna().mean())
    if missing > 0.9:
        raise UploadError(f"{missing:.0%} of the names in {p.image_column!r} are not in the ZIP")
    if missing:
        notes.append(f"{int(out.isna().sum())} rows have no matching image")
    return out


def _text(df, p: Proposal) -> pd.Series:
    if not p.text_column:
        return pd.Series(None, index=df.index, dtype=object)
    s = df[p.text_column]
    return s.map(lambda v: None if pd.isna(v) or not str(v).strip() else str(v)).astype(object)


def _split(df, items, p: Proposal, base_dir, notes, seed) -> pd.DataFrame:
    """Locked test split: the user's holdout, else the latest rows, else stratified."""
    test = df["__test__"].to_numpy()
    y = items[p.target]
    if p.time_column:
        t = pd.to_datetime(df[p.time_column], errors="coerce", format="mixed", utc=True)
        if t.isna().mean() > 0.05:
            raise UploadError(f"{p.time_column!r} is not a usable time column")
        order = t.fillna(t.min()).rank(method="first").to_numpy()
        split = np.full(len(df), "train", dtype=object)
        if test.any():
            split[test] = "test"
            cut = np.quantile(order[~test], 0.75)
            split[~test & (order > cut)] = "val"
        else:
            split[order > 0.6 * len(df)] = "val"
            split[order > 0.8 * len(df)] = "test"
        notes.append(f"split by time on {p.time_column!r}: the latest rows are the test set")
        train_y = set(y[split == "train"])
        if set(y) - train_y or min((split == s).sum() for s in ("train", "val", "test")) < 20:
            raise UploadError("a split by time leaves a class or a split without rows; "
                              "use a random split")  # fmt: skip
        return pd.DataFrame({ID: items[ID], "split": split})

    groups = _groups(items, p, base_dir)
    n_dup = len(groups) - len(np.unique(groups))
    if n_dup > 0.3 * len(items):  # a coarse table repeats itself naturally
        groups = np.arange(len(items))
        n_dup = 0
    items[GROUP] = groups
    if test.any():
        return _plain_split(items, y, test, seed)
    if n_dup:
        notes.append(f"{n_dup} duplicate rows were kept in the same split as their original")
    try:
        splits = make_splits(items, ID, p.target, seed=seed, group_column=GROUP)
        split = splits.set_index(ID).loc[items[ID], "split"].to_numpy()
        if all(set(y[split == s]) == set(y) for s in ("train", "val", "test")):
            return splits
    except ValueError:  # a class whose rows fall into a few groups cannot be stratified
        pass
    return _plain_split(items, y, test, seed)


def _plain_split(items, y, test, seed) -> pd.DataFrame:
    """Stratified without groups: each class is dealt out 60/20/20 (75/25 with a holdout)."""
    rng = np.random.default_rng(seed)
    split = np.full(len(items), "train", dtype=object)
    split[test] = "test"
    for c in y.unique():
        idx = rng.permutation(np.flatnonzero((y == c).to_numpy() & ~test))
        n = len(idx)
        if test.any():
            split[idx[: max(1, n // 4)]] = "val"
        else:
            split[idx[: n // 5]] = "test"
            split[idx[n // 5 : 2 * (n // 5)]] = "val"
    return pd.DataFrame({ID: items[ID], "split": split})


def _groups(items, p: Proposal, base_dir: Path) -> np.ndarray:
    """Rows with the same content share a group, so no copy crosses the split."""
    if p.image_column:
        paths = [base_dir / v if isinstance(v, str) else None for v in items[IMAGE]]
        texts = items[TEXT].fillna("-").astype(str).str.lower().to_numpy()
        return duplicate_groups(texts, paths)
    cols = [c for c in (TEXT, *p.categorical, *p.numeric) if c in items]
    key = pd.util.hash_pandas_object(items[cols].astype(str), index=False)
    return pd.factorize(key)[0]
