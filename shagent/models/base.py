"""Common model interface: every model takes a dict of modality blocks."""

from __future__ import annotations

from typing import Protocol

import numpy as np

Blocks = dict[str, np.ndarray]


class Model(Protocol):
    name: str

    def fit(
        self,
        train: Blocks,
        y_train: np.ndarray,
        val: Blocks,
        y_val: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> Model: ...

    def predict_proba(self, blocks: Blocks) -> np.ndarray: ...


def make_model(kind: str, n_classes: int, seed: int = 42, **kwargs) -> Model:
    if kind == "mlp":
        from shagent.models.fusion_mlp import FusionMLP

        return FusionMLP(n_classes=n_classes, seed=seed, **kwargs)
    if kind == "lgbm":
        from shagent.models.lgbm import LGBMModel

        return LGBMModel(n_classes=n_classes, seed=seed, **kwargs)
    raise ValueError(f"unknown model kind {kind!r} (expected 'mlp' or 'lgbm')")
