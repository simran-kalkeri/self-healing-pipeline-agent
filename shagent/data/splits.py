"""Stratified train/val/test splits with a locked test set.

The test split is created once and then locked: a hash of its ids is written to
``splits.lock.json``. Later runs reuse the same split and refuse to continue if
the split file was changed. The agent may modify train (and val for some
faults) but is never shown test; test is only used for the final report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from shagent import config


class SplitLockError(RuntimeError):
    pass


def _ids_hash(ids) -> str:
    joined = ",".join(str(i) for i in sorted(ids))
    return hashlib.sha256(joined.encode()).hexdigest()


def make_splits(
    items: pd.DataFrame,
    id_column: str,
    target: str,
    fractions: dict[str, float] = config.SPLIT_FRACTIONS,
    seed: int = config.SEED,
    group_column: str | None = None,
) -> pd.DataFrame:
    """Return a DataFrame [id, split] with stratified train/val/test assignment.

    With *group_column*, whole groups are assigned to one split (stratified by each
    group's first label), so near-duplicate items never end up on both sides.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {fractions}")
    if group_column and group_column in items.columns:
        groups = items.groupby(group_column, sort=True)[target].first().reset_index()
        unit = make_splits(groups, group_column, target, fractions, seed)
        split_of = dict(zip(unit[group_column], unit["split"], strict=True))
        out = pd.DataFrame(
            {id_column: items[id_column].to_numpy(), "split": items[group_column].map(split_of)}
        )
        return out.sort_values(id_column).reset_index(drop=True)
    ids, y = items[id_column].to_numpy(), items[target].to_numpy()
    test_frac = fractions["test"]
    val_frac = fractions["val"] / (1.0 - test_frac)

    rest_ids, test_ids, rest_y, _ = train_test_split(
        ids, y, test_size=test_frac, stratify=y, random_state=seed
    )
    train_ids, val_ids = train_test_split(
        rest_ids, test_size=val_frac, stratify=rest_y, random_state=seed
    )
    parts = [
        pd.DataFrame({id_column: part, "split": name})
        for name, part in (("train", train_ids), ("val", val_ids), ("test", test_ids))
    ]
    return pd.concat(parts, ignore_index=True).sort_values(id_column).reset_index(drop=True)


def create_or_load_splits(
    items: pd.DataFrame,
    id_column: str,
    target: str,
    splits_path: Path = config.SPLITS_PATH,
    lock_path: Path = config.SPLITS_LOCK_PATH,
    seed: int = config.SEED,
    group_column: str | None = "dup_group",
) -> pd.DataFrame:
    """Create splits on first use; afterwards load and verify them against the lock."""
    if lock_path.exists():
        return load_splits(splits_path, lock_path, id_column, expected_ids=items[id_column])

    splits = make_splits(items, id_column, target, seed=seed, group_column=group_column)
    splits_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_parquet(splits_path, index=False)
    test_ids = splits.loc[splits["split"] == "test", id_column]
    lock = {
        "seed": seed,
        "grouped_by": group_column if group_column in items.columns else None,
        "counts": splits["split"].value_counts().to_dict(),
        "test_ids_sha256": _ids_hash(test_ids),
        "all_ids_sha256": _ids_hash(splits[id_column]),
    }
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"[splits] created and locked: {lock['counts']}")
    return splits


def load_splits(
    splits_path: Path, lock_path: Path, id_column: str, expected_ids=None
) -> pd.DataFrame:
    splits = pd.read_parquet(splits_path)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    test_ids = splits.loc[splits["split"] == "test", id_column]
    if _ids_hash(test_ids) != lock["test_ids_sha256"]:
        raise SplitLockError("Locked test split was modified. Refusing to continue.")
    if splits[id_column].duplicated().any():
        raise SplitLockError("An id appears in more than one split.")
    if expected_ids is not None and _ids_hash(expected_ids) != lock["all_ids_sha256"]:
        raise SplitLockError(
            "Items no longer match the ids the splits were created for. "
            "Delete splits.lock.json only if you intend to create a new benchmark."
        )
    return splits
