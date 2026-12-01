"""Reference profile: a snapshot of the dataset and the model while known healthy.

Saved once (``python -m shagent.cli profile``) and compared against on every later
run. It holds, per split:

- the distribution of every view column (categorical frequencies, numeric
  quantiles and a value sample for two-sample tests, null rates),
- a sample of image and text embeddings (for a train-vs-reference classifier),
- the healthy model's behaviour: val error rate and out-of-fold label-suspect rate
  per slice, per-class F1 and calibration, plus fixed embedding clusters.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from shagent.generic.view import categorical_columns, numeric_columns, tokens

SAMPLE = 3000
N_BINS = 5
N_CLUSTERS = 12
SPLITS = ("train", "val")


def ece(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = proba.max(1), proba.argmax(1)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def summarize(view: pd.DataFrame, rng: np.random.Generator) -> dict:
    out = {}
    for c in categorical_columns(view):
        freq = view[c].value_counts(normalize=True)
        out[c] = {
            "type": "cat",
            "freq": freq.head(300).round(6).to_dict(),
            "n_unique": int(view[c].nunique()),
        }
    for c in numeric_columns(view):
        x = view[c].to_numpy(dtype=float)
        ok = x[~np.isnan(x)]
        s = {"type": "num", "null": float(np.isnan(x).mean()), "n": int(len(ok))}
        if len(ok):
            s |= {
                "quantiles": np.quantile(ok, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).tolist(),
                "mean": float(ok.mean()),
                "std": float(ok.std()),
                "n_unique": int(len(np.unique(ok))),
            }
            if s["n_unique"] <= 30:
                vals, counts = np.unique(ok, return_counts=True)
                s["freq"] = {
                    str(v): round(float(k / len(ok)), 6) for v, k in zip(vals, counts, strict=True)
                }
            s["sample"] = rng.choice(ok, size=min(SAMPLE, len(ok)), replace=False)
        out[c] = s
    return out


def slice_keys(
    view: pd.DataFrame, bins: dict[str, list[float]], clusters: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Boolean mask per slice ("season=Winter", "image_brightness bin 1/5", ...)."""
    keys = {}
    for c in categorical_columns(view):
        if c == "split":
            continue
        for v in view[c].unique():
            keys[f"{c}={v}"] = (view[c] == v).to_numpy()
    for c, edges in bins.items():
        if c not in view.columns:
            continue
        x = view[c].to_numpy(dtype=float)
        b = np.digitize(x, edges)
        for k in range(len(edges) + 1):
            keys[f"{c} bin {k + 1}/{len(edges) + 1}"] = (b == k) & ~np.isnan(x)
        if np.isnan(x).any():
            keys[f"{c} missing"] = np.isnan(x)
    if clusters is not None:
        for k in np.unique(clusters):
            keys[f"embedding cluster {k}"] = clusters == k
    return keys


def slice_rates(flag: np.ndarray, keys: dict[str, np.ndarray], min_n: int = 30) -> dict:
    return {k: [int(m.sum()), float(flag[m].mean())] for k, m in keys.items() if m.sum() >= min_n}


@dataclass
class Reference:
    profile: dict  # split -> column -> summary
    vocab: list[str]
    bins: dict[str, list[float]]
    perf: dict = field(default_factory=dict)  # val error / suspect rates, class F1, ece
    emb: dict[str, np.ndarray] = field(default_factory=dict)  # "<split>/<modality>" -> sample
    cluster_pca: tuple | None = None  # (mean, components, centroids)

    # clusters ----------------------------------------------------------------------
    def clusters(self, emb_rows: np.ndarray) -> np.ndarray | None:
        if self.cluster_pca is None:
            return None
        mean, comps, cents = self.cluster_pca
        z = (emb_rows - mean) @ comps.T
        return ((z[:, None, :] - cents[None]) ** 2).sum(-1).argmin(1)

    # persistence -------------------------------------------------------------------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {f"emb::{k}": v for k, v in self.emb.items()}
        profile = {}
        for split, cols in self.profile.items():
            profile[split] = {}
            for c, s in cols.items():
                s = dict(s)
                if "sample" in s:
                    arrays[f"sample::{split}::{c}"] = s.pop("sample")
                profile[split][c] = s
        if self.cluster_pca is not None:
            for name, arr in zip(
                ("mean", "components", "centroids"), self.cluster_pca, strict=True
            ):
                arrays[f"cluster::{name}"] = arr
        np.savez_compressed(folder / "reference.npz", **arrays)
        meta = {"profile": profile, "vocab": self.vocab, "bins": self.bins, "perf": self.perf}
        (folder / "reference.json").write_text(json.dumps(meta, default=float), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Reference:
        meta = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
        arrays = np.load(folder / "reference.npz")
        profile = meta["profile"]
        emb, pca = {}, {}
        for key in arrays.files:
            kind, _, rest = key.partition("::")
            if kind == "sample":
                split, _, col = rest.partition("::")
                profile[split][col]["sample"] = arrays[key]
            elif kind == "emb":
                emb[rest] = arrays[key]
            elif kind == "cluster":
                pca[rest] = arrays[key]
        cluster = (pca["mean"], pca["components"], pca["centroids"]) if pca else None
        return cls(profile, meta["vocab"], meta["bins"], meta["perf"], emb, cluster)


def concat_emb(emb: dict, rows: np.ndarray) -> np.ndarray:
    return np.hstack([emb["image"][rows], emb["text"][rows]])


def build_reference(
    view: pd.DataFrame,
    emb: dict | None,
    classes: list[str],
    val_ids=None,
    val_y=None,
    val_proba=None,
    suspect_ids=None,
    seed: int = 0,
) -> Reference:
    """*view* must be built from the healthy dataset (all splits); *emb* row-aligned with it.

    The vocabulary is taken from the reference train text, so a text with many unknown
    words later shows up as a high ``text_oov``."""
    rng = np.random.default_rng(seed)
    is_split = {s: (view["split"] == s).to_numpy() for s in SPLITS}
    ref_emb = {}
    if emb is not None:
        for s in SPLITS:
            idx = np.flatnonzero(is_split[s])
            pick = rng.choice(idx, size=min(SAMPLE, len(idx)), replace=False)
            for m in ("image", "text"):
                ref_emb[f"{s}/{m}"] = emb[m][pick].astype(np.float32)

    num = numeric_columns(view)
    bins = {}
    for c in num:
        x = view.loc[is_split["train"] | is_split["val"], c].dropna().to_numpy()
        if len(np.unique(x)) <= 2:
            bins[c] = [0.5] if set(np.unique(x)) <= {0.0, 1.0} else []
        elif len(x):
            bins[c] = np.unique(np.quantile(x, np.linspace(0, 1, N_BINS + 1)[1:-1])).tolist()
    bins = {c: e for c, e in bins.items() if e}

    profile = {s: summarize(view[is_split[s]], rng) for s in SPLITS}
    ref = Reference(profile, [], bins, emb=ref_emb)

    if emb is not None:
        x = concat_emb(emb, is_split["val"])
        pca = PCA(n_components=min(16, x.shape[1]), random_state=seed).fit(x)
        km = KMeans(n_clusters=N_CLUSTERS, n_init=4, random_state=seed).fit(pca.transform(x))
        ref.cluster_pca = (pca.mean_, pca.components_, km.cluster_centers_)

    if val_proba is not None:
        ref.perf = performance(view, ref, emb, classes, val_ids, val_y, val_proba, suspect_ids)
    return ref


def performance(
    view, ref: Reference, emb, classes, val_ids, val_y, val_proba, suspect_ids=None
) -> dict:
    """The model-behaviour part of a profile (also computed for the current run)."""
    from sklearn.metrics import f1_score

    pos = pd.Series(np.arange(len(view)), index=view.index)
    vrows = pos.loc[val_ids].to_numpy()
    v = view.iloc[vrows]
    clusters = ref.clusters(concat_emb(emb, vrows)) if emb is not None else None
    wrong = (val_proba.argmax(1) != val_y).astype(float)
    per_class = f1_score(
        val_y, val_proba.argmax(1), labels=range(len(classes)), average=None, zero_division=0
    )
    out = {
        "val_error": float(wrong.mean()),
        "val_slices": slice_rates(wrong, slice_keys(v, ref.bins, clusters)),
        "class_f1": {c: float(f) for c, f in zip(classes, per_class, strict=True)},
        "ece": ece(val_y, val_proba),
        "confidence": float(val_proba.max(1).mean()),
    }
    if suspect_ids is not None:
        t = view[view["split"] == "train"]
        flag = t.index.isin(list(suspect_ids)).astype(float)
        out["train_suspect"] = float(flag.mean())
        out["train_slices"] = slice_rates(flag, slice_keys(t, ref.bins))
    return out


def vocabulary(texts, top: int = 5000) -> list[str]:
    counts = pd.Series([t for x in texts for t in tokens(x)]).value_counts()
    return counts.head(top).index.tolist()
