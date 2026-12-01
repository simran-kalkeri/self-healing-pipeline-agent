"""What a repair works on: a versioned snapshot of the whole pipeline.

A ``Version`` bundles the dataset, the *effective* contract (a repair may drop a
column from it), the training config and optional per-row sample weights. Repairs
are pure functions ``Version -> Version``: they copy, never mutate, so the agent
can roll back to the parent version when a repair makes things worse.

Rules every repair follows (checked by tests/test_agent.py):
- the locked test split's rows are never changed, except by pipeline-level fixes
  that apply identically to every row (renaming a column back, dropping a feature);
- at most ``MAX_DROP_FRACTION`` of the original train rows may be removed in total,
  and a class is never removed, so the agent cannot buy val F1 by deleting hard rows.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from shagent.data.contract import Contract
from shagent.faults.base import Dataset

MAX_DROP_FRACTION = 0.20


class TrainConfig(BaseModel):
    model: Literal["mlp", "lgbm"] = "mlp"
    class_weight: bool = False
    oversample: bool = False
    modality_dropout: float = 0.0
    hidden: int = 256
    dropout: float = 0.2
    lr: float = 1e-3


@dataclass
class Version:
    ds: Dataset
    contract: Contract
    config: TrainConfig = field(default_factory=TrainConfig)
    sample_weights: pd.Series | None = None  # weight per train id
    parent: str | None = None
    changelog: list[str] = field(default_factory=list)
    n_train_original: int | None = None

    def __post_init__(self) -> None:
        if self.n_train_original is None:
            self.n_train_original = len(self.ds.ids_in("train"))

    @property
    def id(self) -> str:
        h = hashlib.sha256()
        h.update(pd.util.hash_pandas_object(self.ds.items, index=False).values.tobytes())
        h.update(pd.util.hash_pandas_object(self.ds.splits, index=False).values.tobytes())
        h.update(self.contract.model_dump_json().encode())
        h.update(self.config.model_dump_json().encode())
        if self.sample_weights is not None:
            h.update(np.round(self.sample_weights.to_numpy(), 6).tobytes())
        return h.hexdigest()[:12]

    def child(self, **changes) -> Version:
        """A copy with *changes* applied and this version as parent."""
        ds = changes.pop("ds", None) or self.ds.copy()
        return replace(self, ds=ds, parent=self.id, changelog=list(self.changelog), **changes)

    def rows_dropped(self) -> int:
        return self.n_train_original - len(self.ds.ids_in("train"))

    def drop_budget(self) -> int:
        """How many more train rows may still be removed."""
        return max(0, int(MAX_DROP_FRACTION * self.n_train_original) - self.rows_dropped())


class RepairResult(BaseModel):
    action: str
    changes: list[str] = Field(default_factory=list)
    rows_changed: int = 0
    rows_dropped: int = 0
    skipped: str | None = None  # why nothing was done
    skill: dict | None = None  # a generated repair, saved as a skill if it works

    model_config = {"arbitrary_types_allowed": True}


def drop_rows(ds: Dataset, ids) -> Dataset:
    """Remove *ids* (train rows only) from items and splits."""
    ids = set(ids) & set(ds.ids_in("train").tolist())
    out = ds.copy()
    out.items = out.items[~out.items[ds.id_column].isin(ids)].reset_index(drop=True)
    out.splits = out.splits[~out.splits[ds.id_column].isin(ids)].reset_index(drop=True)
    return out


def keep_classes(ds: Dataset, target: str, ids: list) -> list:
    """Drop candidates minus enough rows that every class keeps >= 5 train rows."""
    train = ds.items[ds.items[ds.id_column].isin(ds.ids_in("train"))]
    counts = train[target].value_counts()
    label = train.set_index(ds.id_column)[target]
    kept, removed = [], {}
    for i in ids:
        c = label.get(i)
        if c is None:
            continue
        if counts[c] - removed.get(c, 0) > 5:
            removed[c] = removed.get(c, 0) + 1
            kept.append(i)
    return kept


def jsonable(obj):
    return json.loads(json.dumps(obj, default=str))
