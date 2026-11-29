"""Shared types for fault injection.

A fault takes a clean ``Dataset`` and returns a broken copy plus a ``GroundTruth``
that records exactly what was broken. Diagnostics never see the ground truth;
the bench uses it to score them.

Rules every injector follows:
- the input dataset is never modified (images are written to a new folder);
- the locked test split is never touched, so test F1 stays an honest measure;
- all randomness comes from the ``rng`` argument, so a seed reproduces a scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Dataset:
    items: pd.DataFrame
    splits: pd.DataFrame  # [id_column, "split"]
    base_dir: Path  # image_path values are relative to this
    id_column: str = "id"

    def split_of(self) -> pd.Series:
        """Split name for every row of ``items`` (aligned by position)."""
        merged = self.items[[self.id_column]].merge(self.splits, on=self.id_column, how="left")
        return merged["split"].set_axis(self.items.index)

    def ids_in(self, split: str) -> np.ndarray:
        return self.splits.loc[self.splits["split"] == split, self.id_column].to_numpy()

    def copy(self) -> Dataset:
        return replace(self, items=self.items.copy(), splits=self.splits.copy())


@dataclass
class GroundTruth:
    fault: str
    params: dict
    rows: list = field(default_factory=list)  # affected ids
    columns: list[str] = field(default_factory=list)  # affected columns / modalities
    classes: list[str] = field(default_factory=list)  # affected classes
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "fault": self.fault,
            "params": self.params,
            "n_rows": len(self.rows),
            "columns": self.columns,
            "classes": self.classes,
            "details": self.details,
        }


def sample_ids(ids: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    n = int(round(len(ids) * frac))
    return rng.choice(ids, size=n, replace=False) if n else ids[:0]


def fault_dir(ds: Dataset, name: str) -> Path:
    """Folder (relative to base_dir) where a fault writes its modified images."""
    rel = Path("faults") / name
    (ds.base_dir / rel).mkdir(parents=True, exist_ok=True)
    return rel
