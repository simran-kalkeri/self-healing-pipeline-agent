from __future__ import annotations

import json

import pandas as pd
import pytest

from shagent import config
from shagent.data.contract import load_contract, validate
from shagent.data.splits import SplitLockError, create_or_load_splits, make_splits


def test_project_contract_loads_and_excludes_leaky_columns():
    c = load_contract(config.CONTRACT_PATH)
    assert c.target.column == "articleType"
    assert "masterCategory" not in c.feature_columns
    assert "subCategory" not in c.feature_columns
    assert c.target.column not in c.feature_columns


def test_prepare_writes_items_images_and_drops_rare_class(prepared):
    items, processed = prepared
    assert set(items["articleType"]) == {"Shirts", "Shoes", "Watches"}
    assert len(items) == 90
    assert all((processed / p).exists() for p in items["image_path"])
    meta = json.loads((processed / "metadata.json").read_text())
    assert meta["classes"] == ["Shirts", "Shoes", "Watches"]
    assert "productDisplayName" not in items.columns and "text" in items.columns


def test_validate_catches_each_violation_type(prepared, contract):
    items, _ = prepared
    assert validate(items, contract, classes=["Shirts", "Shoes", "Watches"]) == []

    broken = items.drop(columns=["gender"])
    assert any(v.check == "missing_column" for v in validate(broken, contract))

    broken = items.assign(year=items["year"].astype(str))
    assert any(v.check == "dtype" and v.column == "year" for v in validate(broken, contract))

    broken = items.copy()
    broken.loc[: len(items) // 2, "season"] = None
    assert any(v.check == "null_fraction" for v in validate(broken, contract))

    broken = pd.concat([items, items.head(2)])
    assert any(v.check == "duplicate_id" for v in validate(broken, contract))

    assert any(v.check == "unknown_class" for v in validate(items, contract, classes=["Shoes"]))


def test_splits_are_disjoint_stratified_and_deterministic(prepared):
    items, _ = prepared
    a = make_splits(items, "id", "articleType", seed=1)
    b = make_splits(items, "id", "articleType", seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert not a["id"].duplicated().any()
    assert set(a["id"]) == set(items["id"])
    counts = a["split"].value_counts()
    assert counts["train"] == 54 and counts["val"] == 18 and counts["test"] == 18
    test = a[a["split"] == "test"].merge(items, on="id")
    assert test["articleType"].value_counts().nunique() == 1  # equal share per class


def test_locked_split_is_reused_and_tampering_detected(prepared, tmp_path):
    items, _ = prepared
    sp, lock = tmp_path / "splits.parquet", tmp_path / "splits.lock.json"
    first = create_or_load_splits(items, "id", "articleType", sp, lock, seed=1)
    again = create_or_load_splits(items, "id", "articleType", sp, lock, seed=999)
    pd.testing.assert_frame_equal(first, again)  # seed ignored once locked

    tampered = first.copy()
    swap_test = tampered.index[tampered["split"] == "test"][0]
    swap_train = tampered.index[tampered["split"] == "train"][0]
    tampered.loc[[swap_test, swap_train], "split"] = ["train", "test"]
    tampered.to_parquet(sp, index=False)
    with pytest.raises(SplitLockError):
        create_or_load_splits(items, "id", "articleType", sp, lock)


def test_split_lock_rejects_changed_items(prepared, tmp_path):
    items, _ = prepared
    sp, lock = tmp_path / "s.parquet", tmp_path / "s.lock.json"
    create_or_load_splits(items, "id", "articleType", sp, lock)
    with pytest.raises(SplitLockError):
        create_or_load_splits(items.iloc[1:], "id", "articleType", sp, lock)


def test_grouped_split_keeps_each_group_in_one_split():
    import numpy as np
    import pandas as pd

    from shagent.data.splits import make_splits

    rng = np.random.default_rng(0)
    n = 600
    items = pd.DataFrame({"id": np.arange(n), "y": rng.choice(["a", "b", "c"], n)})
    items["dup_group"] = items["id"] // 3  # groups of three re-listings
    items["y"] = items.groupby("dup_group")["y"].transform("first")
    splits = make_splits(items, "id", "y", group_column="dup_group")
    per_group = items.merge(splits, on="id").groupby("dup_group")["split"].nunique()
    assert per_group.max() == 1
    assert splits["split"].value_counts(normalize=True)["train"] == pytest.approx(0.6, abs=0.03)
