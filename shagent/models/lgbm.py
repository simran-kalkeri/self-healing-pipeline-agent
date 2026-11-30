"""LightGBM on the concatenated modality blocks (a second, non-neural model type)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from shagent.models.base import Blocks


def _concat(blocks: Blocks) -> np.ndarray:
    return np.concatenate([blocks[m] for m in sorted(blocks)], axis=1)


class LGBMModel:
    name = "lgbm"

    def __init__(
        self,
        n_classes: int,
        seed: int = 42,
        n_estimators: int = 600,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        colsample_bytree: float = 0.3,
        early_stopping_rounds: int = 30,
        class_weight: str | None = None,
        n_jobs: int = -1,
    ) -> None:
        self.n_classes = n_classes
        self.early_stopping_rounds = early_stopping_rounds
        self.clf = lgb.LGBMClassifier(
            objective="multiclass" if n_classes > 2 else "binary",
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            colsample_bytree=colsample_bytree,
            subsample=0.8,
            subsample_freq=1,
            class_weight=class_weight,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        )

    def fit(
        self,
        train: Blocks,
        y_train: np.ndarray,
        val: Blocks,
        y_val: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> LGBMModel:
        self.clf.fit(
            _concat(train),
            y_train,
            sample_weight=sample_weight,
            eval_set=[(_concat(val), y_val)],
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
        return self

    def predict_proba(self, blocks: Blocks) -> np.ndarray:
        proba = self.clf.predict_proba(_concat(blocks))
        if proba.shape[1] != self.n_classes:  # a class absent from train
            full = np.zeros((len(proba), self.n_classes), dtype=proba.dtype)
            full[:, self.clf.classes_] = proba
            proba = full
        return proba
