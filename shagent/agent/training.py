"""train_eval: fit the version's model config and measure it on val.

The locked test blocks are kept with the fitted model but only scored by the
final report, once per run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from shagent.features.dataset import build_feature_set
from shagent.models import make_model
from shagent.models.metrics import evaluate
from shagent.repairs.base import Version


@dataclass
class Trained:
    version_id: str
    crashed: str | None = None
    val: dict = field(default_factory=dict)
    slices: dict = field(default_factory=dict)
    model: object | None = None
    test: tuple | None = None  # (blocks, y), scored only by the final report
    val_ids: np.ndarray | None = None
    val_y: np.ndarray | None = None
    val_proba: np.ndarray | None = None

    @property
    def val_f1(self) -> float | None:
        return None if self.crashed else self.val["macro_f1"]

    def test_metrics(self, classes) -> dict | None:
        if self.model is None:
            return None
        blocks, y = self.test
        return evaluate(y, self.model.predict_proba(blocks), classes)


def _oversample(y: np.ndarray, rng: np.random.Generator, ratio: float = 0.5) -> np.ndarray:
    counts = np.bincount(y)
    target = int(ratio * np.median(counts[counts > 0]))
    idx = [np.arange(len(y))]
    for k, c in enumerate(counts):
        if 0 < c < target:
            idx.append(rng.choice(np.flatnonzero(y == k), size=target - c, replace=True))
    return np.concatenate(idx)


def _slices(items: pd.DataFrame, ids, y, pred, columns, min_rows: int = 30) -> dict:
    """Val accuracy per tabular value, worst first (gap to overall accuracy)."""
    overall = float((y == pred).mean())
    out = {}
    lookup = items.drop_duplicates("__id__").set_index("__id__")
    for col in columns:
        if col not in lookup.columns:
            continue
        vals = lookup.loc[ids, col].astype(str).to_numpy()
        for v in np.unique(vals):
            m = vals == v
            if m.sum() >= min_rows:
                out[f"{col}={v}"] = round(float((y[m] == pred[m]).mean()) - overall, 4)
    return dict(sorted(out.items(), key=lambda kv: kv[1])[:5])


def train_eval(version: Version, emb: dict, classes: list[str], seed: int = 42) -> Trained:
    ds, contract, cfg = version.ds, version.contract, version.config
    try:
        fs = build_feature_set(ds.items, ds.splits, emb, contract, classes)
    except Exception as exc:  # renamed / retyped columns crash the unrepaired pipeline
        return Trained(version.id, crashed=f"{type(exc).__name__}: {str(exc)[:160]}")
    tr, va, te = fs.splits["train"], fs.splits["val"], fs.splits["test"]
    x_tr, y_tr = tr.blocks, tr.y
    weights = None
    if version.sample_weights is not None:
        weights = pd.Series(tr.ids).map(version.sample_weights).fillna(1.0).to_numpy()
    if cfg.oversample:
        idx = _oversample(y_tr, np.random.default_rng(seed))
        x_tr = {m: b[idx] for m, b in x_tr.items()}
        y_tr = y_tr[idx]
        weights = None if weights is None else weights[idx]

    kwargs = {}
    if cfg.model == "mlp":
        kwargs = {
            "hidden": cfg.hidden,
            "dropout": cfg.dropout,
            "lr": cfg.lr,
            "modality_dropout": cfg.modality_dropout,
        }
        if cfg.class_weight:
            counts = np.bincount(y_tr, minlength=len(classes)).astype(float)
            cw = np.where(counts > 0, counts.sum() / (len(classes) * np.maximum(counts, 1)), 0)
            kwargs["class_weight"] = cw
    elif cfg.class_weight:
        kwargs["class_weight"] = "balanced"
    try:
        model = make_model(cfg.model, len(classes), seed=seed, **kwargs)
        model.fit(x_tr, y_tr, va.blocks, va.y, sample_weight=weights)
    except Exception as exc:
        return Trained(version.id, crashed=f"{type(exc).__name__}: {str(exc)[:160]}")
    proba = model.predict_proba(va.blocks)
    val = evaluate(va.y, proba, classes)
    items = ds.items.assign(__id__=ds.items[ds.id_column])
    slices = _slices(items, va.ids, va.y, proba.argmax(1), contract.tabular.categorical)
    return Trained(
        version.id,
        val=val,
        slices=slices,
        model=model,
        test=(te.blocks, te.y),
        val_ids=va.ids,
        val_y=va.y,
        val_proba=proba,
    )
