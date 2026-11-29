"""Shared types for diagnostics.

A diagnostic looks at a (possibly broken) dataset and returns ``Finding`` objects.
It sees train and val only: the locked test split is never inspected.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import BaseModel, Field

from shagent.data.contract import Contract
from shagent.faults.base import Dataset

VISIBLE_SPLITS = ("train", "val")


class Finding(BaseModel):
    diagnostic: str
    fired: bool  # True = this looks like a real problem, not normal noise
    fault_hint: str  # which known fault family this points to (F1..F8) or "unknown"
    score: float  # diagnostic-specific strength, higher = worse
    summary: str
    rows: list = Field(default_factory=list)  # suspect ids (train/val only)
    columns: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)


@dataclass
class Context:
    ds: Dataset
    contract: Contract
    classes: list[str]
    embeddings: dict[str, np.ndarray] | None = None  # row-aligned with ds.items
    seed: int = 0
    _cache: dict = field(default_factory=dict)

    @property
    def split(self) -> np.ndarray:
        if "split" not in self._cache:
            self._cache["split"] = self.ds.split_of().to_numpy()
        return self._cache["split"]

    def mask(self, *splits: str) -> np.ndarray:
        return np.isin(self.split, splits or VISIBLE_SPLITS)

    @property
    def ids(self) -> np.ndarray:
        return self.ds.items[self.ds.id_column].to_numpy()

    @property
    def labels(self) -> np.ndarray:
        return self.ds.items[self.contract.target.column].to_numpy()
