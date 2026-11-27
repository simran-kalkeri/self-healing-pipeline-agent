"""Assemble per-split, per-modality feature blocks."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from shagent.data.contract import Contract
from shagent.features.tabular import TabularEncoder

MODALITIES = ("image", "text", "tabular")


@dataclass
class SplitData:
    ids: np.ndarray
    y: np.ndarray
    blocks: dict[str, np.ndarray]  # modality -> (n, d)

    def select(self, modalities) -> dict[str, np.ndarray]:
        return {m: self.blocks[m] for m in modalities}


@dataclass
class FeatureSet:
    classes: list[str]
    splits: dict[str, SplitData]
    tabular_feature_names: list[str] = field(default_factory=list)

    @property
    def dims(self) -> dict[str, int]:
        return {m: b.shape[1] for m, b in self.splits["train"].blocks.items()}


def build_feature_set(
    items: pd.DataFrame,
    splits: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    contract: Contract,
    classes: list[str],
) -> FeatureSet:
    """*embeddings* arrays must be row-aligned with *items*."""
    id_col, target = contract.id_column, contract.target.column
    for name, arr in embeddings.items():
        if len(arr) != len(items):
            raise ValueError(f"{name} embeddings have {len(arr)} rows, items have {len(items)}")

    split_of = items[[id_col]].merge(splits, on=id_col, how="left")["split"].to_numpy()
    if pd.isna(split_of).any():
        raise ValueError("some items have no split assignment")

    class_index = {c: i for i, c in enumerate(classes)}
    y_all = items[target].map(class_index)
    if y_all.isna().any():
        raise ValueError("items contain classes outside the class list")
    y_all = y_all.to_numpy(dtype=np.int64)

    train_mask = split_of == "train"
    encoder = TabularEncoder(contract.tabular.categorical, contract.tabular.numeric)
    encoder.fit(items[train_mask])
    tab_all = encoder.transform(items)

    out = {}
    for name in ("train", "val", "test"):
        mask = split_of == name
        out[name] = SplitData(
            ids=items.loc[mask, id_col].to_numpy(),
            y=y_all[mask],
            blocks={
                "image": embeddings["image"][mask],
                "text": embeddings["text"][mask],
                "tabular": tab_all[mask],
            },
        )
    return FeatureSet(classes=classes, splits=out, tabular_feature_names=encoder.feature_names())
