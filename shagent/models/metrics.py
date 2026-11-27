"""Evaluation metrics shared by baselines, the agent and the benchmark."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def evaluate(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict:
    pred = proba.argmax(axis=1)
    labels = list(range(len(classes)))
    per_class = f1_score(y_true, pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, pred, labels=labels, average="weighted", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, pred)),
        "per_class_f1": {c: float(f) for c, f in zip(classes, per_class, strict=True)},
        "n": int(len(y_true)),
    }
