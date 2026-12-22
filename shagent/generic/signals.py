"""Fault-agnostic detectors: they compare against the reference profile and assume
nothing about what kind of fault happened.

- ``profile_shift`` (before training): did any column or modality change, in which
  split, and which rows carry the change?
- ``error_slices`` (after training): did the model get worse, and *where*: which
  slices (tabular values, binned image/text statistics, embedding clusters) have
  more val errors, or more out-of-fold label suspects in train, than they had on
  the healthy reference, beyond the overall change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from shagent.diagnostics.base import Finding
from shagent.generic.reference import (
    SAMPLE,
    SPLITS,
    Reference,
    build_reference,
    performance,
    vocabulary,
)
from shagent.generic.view import base_column, build_view, categorical_columns, numeric_columns

# thresholds (tuned on the clean data and dev faults D1-D5 only)
PSI_LIMIT = 0.1
NEW_VALUE_LIMIT = 0.01
NULL_LIMIT = 0.02
KS_LIMIT = 0.08
TAIL_LIMIT = 0.03
AUC_LIMIT = 0.6
SLICE_EXCESS = 0.04
SLICE_Z = 4.0
CLASS_F1_DROP = 0.05
ECE_CHANGE = 0.03


def _psi(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    a = np.array([p.get(k, 0.0) for k in keys]) + 1e-4
    b = np.array([q.get(k, 0.0) for k in keys]) + 1e-4
    return float(((b - a) * np.log(b / a)).sum())


def _signal(split, column, metric, ref, cur, stat, rows=()):
    return {
        "split": split,
        "column": column,
        "base": base_column(column),
        "metric": metric,
        "ref": ref,
        "cur": cur,
        "stat": round(float(stat), 4),
        "rows": list(rows),
    }


def _column_signals(split: str, view: pd.DataFrame, ref_cols: dict, rng) -> list[dict]:
    out = []
    ids = view.index.to_numpy()
    for c in categorical_columns(view):
        r = ref_cols.get(c)
        if r is None or r["type"] != "cat":
            continue
        cur = view[c].value_counts(normalize=True).to_dict()
        psi = _psi(r["freq"], cur)
        new = [v for v in cur if v not in r["freq"]]
        new_share = float(sum(cur[v] for v in new))
        grown = [
            v
            for v, p in cur.items()
            if p - r["freq"].get(v, 0) > 0.02 and p > 1.5 * r["freq"].get(v, 0)
        ]
        if new_share > NEW_VALUE_LIMIT:
            rows = ids[view[c].isin(new).to_numpy()]
            out.append(_signal(split, c, "new values", 0.0, round(new_share, 4), new_share, rows))
        elif psi > PSI_LIMIT:
            rows = ids[view[c].isin(grown).to_numpy()]
            moved = sorted(
                set(cur) | set(r["freq"]),
                key=lambda v: -abs(cur.get(v, 0) - r["freq"].get(v, 0)),
            )[:3]
            out.append(
                _signal(
                    split,
                    c,
                    "value shares (PSI)",
                    {v: round(r["freq"].get(v, 0), 3) for v in moved},
                    {v: round(cur.get(v, 0), 3) for v in moved},
                    psi,
                    rows,
                )
            )
    for c in numeric_columns(view):
        r = ref_cols.get(c)
        if r is None or r["type"] != "num":
            continue
        x = view[c].to_numpy(dtype=float)
        null = float(np.isnan(x).mean())
        if null - r["null"] > NULL_LIMIT:
            out.append(
                _signal(
                    split,
                    c,
                    "null rate",
                    r["null"],
                    round(null, 4),
                    null - r["null"],
                    ids[np.isnan(x)],
                )
            )
        ok = ~np.isnan(x)
        if ok.sum() < 50 or "sample" not in r:
            continue
        q1, q99 = r["quantiles"][0], r["quantiles"][-1]
        eps = 1e-9 + 1e-6 * max(abs(q1), abs(q99))
        tail = (x < q1 - eps) | (x > q99 + eps)
        excess = float(tail[ok].mean()) - 0.02
        cur_sample = rng.choice(x[ok], size=min(SAMPLE, int(ok.sum())), replace=False)
        ks = ks_2samp(r["sample"], cur_sample).statistic
        if excess > TAIL_LIMIT:
            out.append(
                _signal(
                    split,
                    c,
                    "values outside the reference range",
                    [round(q1, 3), round(q99, 3)],
                    round(float(tail[ok].mean()), 4),
                    excess,
                    ids[tail & ok],
                )
            )
        elif ks > KS_LIMIT:
            rows = []
            if "freq" in r:  # few distinct values: point at the values that piled up
                vals, counts = np.unique(x[ok], return_counts=True)
                share = dict(zip(vals.tolist(), (counts / ok.sum()).tolist(), strict=True))
                grown = [
                    v
                    for v, p in share.items()
                    if p - r["freq"].get(str(v), 0) > 0.02 and p > 1.3 * r["freq"].get(str(v), 0)
                ]
                rows = ids[np.isin(x, grown)]
            q = np.quantile(x[ok], [0.05, 0.5, 0.95]).round(3).tolist()
            out.append(
                _signal(
                    split,
                    c,
                    "distribution (KS)",
                    [round(float(r["quantiles"][i]), 3) for i in (1, 3, 5)],
                    q,
                    ks,
                    rows,
                )
            )
    return out


def _domain_auc(a: np.ndarray, b: np.ndarray, seed: int) -> float:
    x = np.vstack([a, b])
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    z = PCA(n_components=min(32, x.shape[1]), random_state=seed).fit_transform(x)
    p = cross_val_predict(
        LogisticRegression(C=0.1, max_iter=500), z, y, cv=3, method="predict_proba"
    )[:, 1]
    return float(roc_auc_score(y, p))


def profile_shift(
    view: pd.DataFrame, ref: Reference, emb: dict | None, seed: int = 0, splits=SPLITS
) -> Finding:
    rng = np.random.default_rng(seed)
    signals = []
    for split in splits:
        part = view[view["split"] == split]
        signals += _column_signals(split, part, ref.profile[split], rng)
        if emb is not None and ref.emb:
            rows = np.flatnonzero((view["split"] == split).to_numpy())
            pick = rng.choice(rows, size=min(SAMPLE, len(rows)), replace=False)
            for m in ("image", "text"):
                cur = emb[m][pick]
                cur = cur[np.abs(cur).sum(1) > 0]  # missing inputs are a separate signal
                r = ref.emb[f"{split}/{m}"]
                r = r[np.abs(r).sum(1) > 0]
                if len(cur) > 100 and len(r) > 100:
                    auc = _domain_auc(r, cur, seed)
                    if auc > AUC_LIMIT:
                        signals.append(
                            _signal(
                                split,
                                f"{m}_embedding",
                                "embeddings vs reference (AUC)",
                                0.5,
                                round(auc, 3),
                                auc - 0.5,
                            )
                        )
    signals.sort(key=lambda s: -s["stat"])
    rows = sorted({r for s in signals for r in s["rows"]})
    return Finding(
        diagnostic="profile_shift",
        fired=bool(signals),
        fault_hint="unknown",
        score=max([s["stat"] for s in signals], default=0.0),
        summary="; ".join(
            f"{s['split']} {s['column']}: {s['metric']} {_fmt(s['ref'])} -> {_fmt(s['cur'])}"
            for s in signals[:4]
        )
        or "matches the reference",
        rows=rows,
        columns=sorted({s["base"] for s in signals}),
        evidence={
            "signals": [
                {k: v for k, v in s.items() if k != "rows"} | {"n_rows": len(s["rows"])}
                for s in signals[:12]
            ]
        },
    )


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _slice_signals(cur: dict, ref: dict, base_cur: float, base_ref: float, kind: str) -> list[dict]:
    out = []
    shift = base_cur - base_ref
    for key, (n, r1) in cur.items():
        if key not in ref:
            continue
        r0 = ref[key][1]
        expected = min(max(r0 + shift, 1e-3), 1 - 1e-3)
        excess = r1 - expected
        z = excess / np.sqrt(expected * (1 - expected) / n)
        if excess > SLICE_EXCESS and z > SLICE_Z:
            out.append(
                {
                    "kind": kind,
                    "slice": key,
                    "n": n,
                    "ref_rate": round(r0, 4),
                    "rate": round(r1, 4),
                    "excess": round(excess, 4),
                    "z": round(z, 1),
                }
            )
    return sorted(out, key=lambda s: -s["z"])


def error_slices(
    view, ref: Reference, emb, classes, val_ids, val_y, val_proba, suspect_ids=None
) -> Finding:
    cur = performance(view, ref, emb, classes, val_ids, val_y, val_proba, suspect_ids)
    p0 = ref.perf
    found = _slice_signals(
        cur["val_slices"], p0["val_slices"], cur["val_error"], p0["val_error"], "val errors"
    )
    if suspect_ids is not None and "train_slices" in p0:
        found += _slice_signals(
            cur["train_slices"],
            p0["train_slices"],
            cur["train_suspect"],
            p0["train_suspect"],
            "train label suspects",
        )
    drops = {
        c: round(p0["class_f1"][c] - f, 3)
        for c, f in cur["class_f1"].items()
        if p0["class_f1"].get(c, 0) - f > CLASS_F1_DROP
    }
    # A healthy model trained with another seed also differs from the reference model on small
    # slices. Only what is worse than *every* healthy model counts as a change.
    for healthy in p0.get("healthy_runs", []):
        still = {
            s["slice"]
            for s in _slice_signals(
                cur["val_slices"],
                healthy["val_slices"],
                cur["val_error"],
                healthy["val_error"],
                "val errors",
            )
        }
        found = [s for s in found if s["kind"] != "val errors" or s["slice"] in still]
        drops = {
            c: d
            for c, d in drops.items()
            if healthy["class_f1"].get(c, 0) - cur["class_f1"][c] > CLASS_F1_DROP
        }
    ece_change = min((cur["ece"] - h["ece"] for h in [p0, *p0.get("healthy_runs", [])]), key=abs)
    ece_limit = max(ECE_CHANGE, 2 / np.sqrt(len(val_y)))  # ECE is noisy on small val sets
    perf = {
        "val_error": [round(p0["val_error"], 4), round(cur["val_error"], 4)],
        "ece": [round(p0["ece"], 4), round(cur["ece"], 4)],
        "confidence": [round(p0["confidence"], 4), round(cur["confidence"], 4)],
        "class_f1_drops": dict(sorted(drops.items(), key=lambda kv: -kv[1])[:8]),
    }
    if "train_suspect" in cur:
        perf["train_suspect"] = [round(p0["train_suspect"], 4), round(cur["train_suspect"], 4)]
    fired = bool(found or drops or abs(ece_change) > ece_limit)

    # rows in the worst slice (val rows for errors, train rows for label suspects)
    rows: list = []
    columns: list[str] = []
    if found:
        top = found[0]
        split = "val" if top["kind"] == "val errors" else "train"
        part = view[view["split"] == split]
        from shagent.generic.reference import slice_keys

        clusters = None
        if top["slice"].startswith("embedding cluster") and emb is not None:
            pos = pd.Series(np.arange(len(view)), index=view.index)
            from shagent.generic.reference import concat_emb

            clusters = ref.clusters(concat_emb(emb, pos.loc[part.index].to_numpy()))
        mask = slice_keys(part, ref.bins, clusters).get(top["slice"])
        if mask is not None:
            rows = part.index[mask].tolist()
        columns = sorted(
            {
                base_column(s["slice"].split("=")[0].split(" bin")[0].split(" missing")[0])
                for s in found[:5]
            }
        )
    summary = []
    if found:
        summary.append(
            "; ".join(
                f"{s['kind']} in [{s['slice']}] {s['ref_rate']:.0%} -> {s['rate']:.0%}"
                for s in found[:3]
            )
        )
    if drops:
        summary.append("F1 dropped for " + ", ".join(list(perf["class_f1_drops"])[:4]))
    if abs(ece_change) > ece_limit:
        summary.append(f"calibration error {p0['ece']:.3f} -> {cur['ece']:.3f}")
    return Finding(
        diagnostic="error_slices",
        fired=fired,
        fault_hint="unknown",
        score=max([s["excess"] for s in found] + list(drops.values()) + [0.0]),
        summary="; ".join(summary) or "model behaves like the reference",
        rows=rows,
        columns=columns,
        classes=list(drops)[:10],
        evidence={"slices": found[:8], "performance": perf},
    )


def make_reference(
    ds, contract, classes, emb, trained=None, suspect_ids=None, seed: int = 0, healthy_runs=()
) -> Reference:
    """Profile a healthy dataset (+ the model trained on it) as the reference.

    *healthy_runs* are more models trained on the same data with other seeds. They show how
    much a healthy model varies, so that variation is not reported as a fault.
    """
    text_col = contract.modalities["text"].column
    train = ds.items[ds.items[ds.id_column].isin(ds.ids_in("train"))]
    vocab = vocabulary(train[text_col])
    view = build_view(ds, contract, set(vocab))
    kw = {}
    if trained is not None and trained.val_proba is not None:
        kw = {
            "val_ids": trained.val_ids,
            "val_y": trained.val_y,
            "val_proba": trained.val_proba,
            "suspect_ids": suspect_ids,
        }
    ref = build_reference(view, emb, classes, seed=seed, **kw)
    if kw:
        ref.perf["healthy_runs"] = [
            performance(view, ref, emb, classes, t.val_ids, t.val_y, t.val_proba)
            for t in healthy_runs
        ]
    ref.vocab = vocab
    return ref
