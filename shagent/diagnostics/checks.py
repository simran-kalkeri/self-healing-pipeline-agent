"""Diagnostic tools, one per known fault family (BUILD_PLAN section 5).

Each takes a ``Context`` and returns a ``Finding``. Thresholds were chosen so the
tools stay quiet on the clean dataset (see results/fault_bench_detect.md).
"""

from __future__ import annotations

import difflib
import hashlib
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from shagent.data.contract import validate
from shagent.data.dedup import fingerprints, match_pairs
from shagent.diagnostics.base import Context, Finding
from shagent.diagnostics.pixels import robust_z, stats_table
from shagent.features.tabular import TabularEncoder

Diagnostic = Callable[[Context], Finding]


# F7 schema -----------------------------------------------------------------------------
def schema_check(ctx: Context) -> Finding:
    items = ctx.ds.items
    violations = validate(items, ctx.contract, classes=ctx.classes)
    expected = set(ctx.contract.required_columns) | {
        e.column for e in ctx.contract.excluded_columns
    }
    unexpected = [c for c in items.columns if c not in expected]
    suggestions, numeric_parse = {}, {}
    for v in violations:
        if v.check == "missing_column":
            close = difflib.get_close_matches(
                v.column.lower(), [c.lower() for c in unexpected], 1, 0.6
            )
            if close:
                suggestions[v.column] = next(c for c in unexpected if c.lower() == close[0])
        if v.check == "dtype" and v.column in ctx.contract.tabular.numeric:
            parsed = pd.to_numeric(items[v.column], errors="coerce")
            numeric_parse[v.column] = float(parsed.notna().mean())
    modality_cols = {m.column for m in ctx.contract.modalities.values()}
    # null rows in a modality column are the missing-modality tool's job
    schema_v = [
        v for v in violations if not (v.check == "null_fraction" and v.column in modality_cols)
    ]
    return Finding(
        diagnostic="schema_check",
        fired=bool(schema_v),
        fault_hint="F7",
        score=float(len(schema_v)),
        summary="; ".join(f"{v.column}: {v.check} ({v.detail})" for v in schema_v) or "ok",
        columns=sorted({v.column for v in schema_v}),
        evidence={
            "violations": [v.model_dump() for v in schema_v],
            "rename_suggestions": suggestions,
            "numeric_parse_rate": numeric_parse,
        },
    )


# F3 missing modality -------------------------------------------------------------------
def missing_modality(ctx: Context) -> Finding:
    items, visible = ctx.ds.items, ctx.mask()
    rows, cols, rates = [], [], {}
    for name, spec in ctx.contract.modalities.items():
        if ctx.contract.absent(name):  # an upload that never had this modality
            continue
        col = (
            items[spec.column]
            if spec.column in items.columns
            else pd.Series(None, index=items.index)
        )
        if name == "image":
            missing = ~col.map(
                lambda p: isinstance(p, str) and bool(p) and (ctx.ds.base_dir / p).is_file()
            )
        else:
            missing = ~col.map(lambda t: isinstance(t, str) and bool(t.strip()))
        missing = missing.to_numpy() & visible
        rates[name] = float(missing[visible].mean())
        if rates[name] > ctx.contract.null_limit(spec.column):
            cols.append(name)
            rows += ctx.ids[missing].tolist()
    return Finding(
        diagnostic="missing_modality",
        fired=bool(cols),
        fault_hint="F3",
        score=max(rates.values(), default=0.0),
        summary=", ".join(f"{m} missing for {r:.1%} of rows" for m, r in rates.items() if r)
        or "ok",
        rows=sorted(set(rows)),
        columns=cols,
        evidence={"missing_rate": rates},
    )


# F4 class balance ----------------------------------------------------------------------
def class_balance(ctx: Context, min_ratio: float = 0.33) -> Finding:
    y = pd.Series(ctx.labels)
    train = y[ctx.mask("train")].value_counts(normalize=True)
    val = y[ctx.mask("val")].value_counts(normalize=True)
    ratio = train.reindex(ctx.classes).fillna(0) / val.reindex(ctx.classes).replace(0, np.nan)
    ratio = ratio.dropna()
    bad = ratio[ratio < min_ratio].sort_values()
    return Finding(
        diagnostic="class_balance",
        fired=not bad.empty,
        fault_hint="F4",
        score=float(1 - ratio.min()) if len(ratio) else 0.0,
        summary=", ".join(f"{c}: train share {r:.0%} of val share" for c, r in bad.items()) or "ok",
        classes=bad.index.tolist(),
        evidence={"train_to_val_share": ratio.round(3).to_dict()},
    )


# F1 label issues (confident learning) --------------------------------------------------
def _oof_proba(x: np.ndarray, y: np.ndarray, seed: int, folds: int = 5) -> np.ndarray:
    x = PCA(n_components=min(128, x.shape[1], len(x) - 1), random_state=seed).fit_transform(x)
    clf = LogisticRegression(C=1.0, max_iter=300)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_predict(clf, x, y, cv=cv, method="predict_proba")


def label_issues(ctx: Context, fire_rate: float = 0.10) -> Finding:
    """Out-of-fold probabilities + per-class confidence thresholds (Northcutt et al., 2021).

    A row is suspect when its given label is below that class's average self-confidence
    and another class is above *its* threshold. Clean data has some natural label noise,
    so the tool fires only above *fire_rate*.
    """
    if ctx.embeddings is None:
        return Finding(
            diagnostic="label_issues",
            fired=False,
            fault_hint="F1",
            score=0.0,
            summary="skipped: no embeddings",
        )
    train = ctx.mask("train")
    blocks = [ctx.embeddings[m][train] for m in ("image", "text")]
    if any(not np.abs(b).any() for b in blocks) and ctx.contract.tabular.columns:
        # an upload without images or text: judge labels on the table as well
        tab = ctx.contract.tabular
        enc = TabularEncoder(tab.categorical, tab.numeric)
        blocks = [b for b in blocks if np.abs(b).any()]
        blocks.append(enc.fit(ctx.ds.items[train]).transform(ctx.ds.items[train]))
    x = np.hstack(blocks)
    names, y = np.unique(ctx.labels[train], return_inverse=True)
    counts = np.bincount(y)
    keep = counts[y] >= 5  # a class needs a few rows per fold
    proba = np.full((len(y), len(names)), np.nan)
    proba[keep] = _oof_proba(x[keep], y[keep], ctx.seed)

    given = proba[np.arange(len(y)), y]
    thresholds = np.array([np.nanmean(given[y == k]) for k in range(len(names))])
    above = proba >= thresholds
    above[np.arange(len(y)), y] = False
    suspect = keep & (given < thresholds[y]) & above.any(axis=1)
    rate = float(suspect.mean())
    flips = pd.Series(names[np.nanargmax(np.where(above, proba, -1), axis=1)][suspect])
    pairs = (names[y][suspect] + " -> " + flips.to_numpy()).tolist()
    top_pairs = pd.Series(pairs).value_counts().head(5).to_dict()
    # the relabel repair reuses these instead of fitting the out-of-fold model again
    ctx._cache["label_suggestions"] = pd.DataFrame(
        {
            "id": ctx.ids[train][suspect],
            "suggested": flips.to_numpy(),
            "confidence": np.nanmax(np.where(above, proba, -1), axis=1)[suspect],
        }
    )
    return Finding(
        diagnostic="label_issues",
        fired=rate > fire_rate,
        fault_hint="F1",
        score=rate,
        summary=f"{suspect.sum()} train rows ({rate:.1%}) look mislabelled",
        rows=ctx.ids[train][suspect].tolist(),
        columns=[ctx.contract.target.column],
        evidence={"suspect_rate": rate, "top_confusions": top_pairs},
    )


# F2 corrupted images -------------------------------------------------------------------
def _pixel_stats(ctx: Context) -> pd.DataFrame:
    if "pixels" not in ctx._cache:
        visible = ctx.mask()
        ctx._cache["pixels"] = stats_table(ctx.ds.base_dir, ctx.ds.items["image_path"][visible])
    return ctx._cache["pixels"]


def image_quality(ctx: Context, fire_rate: float = 0.05) -> Finding:
    """Per-image quality flags. About 1.5% of the clean catalogue is genuinely blurry or
    heavily compressed, so the tool only *fires* when the flagged rate is well above that;
    the flagged rows are still returned either way."""
    stats = _pixel_stats(ctx)
    z_lap = robust_z(stats["log_lap_var"].to_numpy())
    z_block = robust_z(stats["blockiness"].to_numpy())
    # thresholds measured on 600 clean vs corrupted real product photos
    reasons = {
        "blank": stats["std"].to_numpy() < 2,
        "blurred": z_lap < -6,
        "noisy": stats["flat_noise"].to_numpy() > 30,
        "compressed": z_block > 6,
    }
    emb = ctx.embeddings
    same_space = emb is not None and emb["image"].shape[1] == emb["text"].shape[1]
    if same_space:  # CLIP: an image that disagrees with its own title (generic signal)
        visible = ctx.mask()
        img, txt = ctx.embeddings["image"][visible], ctx.embeddings["text"][visible]
        has_both = (np.abs(img).sum(1) > 0) & (np.abs(txt).sum(1) > 0)
        sim = np.where(has_both, (img * txt).sum(1), np.nan)
        reasons["image_text_mismatch"] = np.nan_to_num(robust_z(sim), nan=0) < -4
    bad = np.zeros(len(stats), dtype=bool)
    for flag in reasons.values():
        bad |= flag
    ids = ctx.ids[ctx.mask()]
    rate = float(bad.mean())
    return Finding(
        diagnostic="image_quality",
        fired=rate > fire_rate,
        fault_hint="F2",
        score=rate,
        summary=f"{bad.sum()} images ({rate:.1%}) look corrupted: "
        + ", ".join(f"{k} {int(v.sum())}" for k, v in reasons.items() if v.any()),
        rows=ids[bad].tolist(),
        columns=["image"] if rate > fire_rate else [],
        evidence={k: int(v.sum()) for k, v in reasons.items()},
    )


# F5 leakage ----------------------------------------------------------------------------
def _file_hash(path) -> str | None:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except (OSError, TypeError):
        return None


def leakage(ctx: Context) -> Finding:
    """Train rows that are a copy (same bytes) or a re-saved near-duplicate of a val row,
    with the same title. Uses the matcher that groups re-listings before splitting
    (shagent.data.dedup), so on correctly split data this finds nothing."""
    if ctx.contract.absent("image"):
        return _table_leakage(ctx)
    items = ctx.ds.items
    tr, va = ctx.mask("train"), ctx.mask("val")
    texts = items["text"].fillna("").astype(str).str.lower().to_numpy()
    visible = tr | va
    paths = [
        ctx.ds.base_dir / p if v and isinstance(p, str) else None
        for p, v in zip(items["image_path"], visible, strict=True)
    ]
    hashes = np.array([_file_hash(p) if p else None for p in paths], dtype=object)
    val_keys = {(h, t) for h, t in zip(hashes[va], texts[va], strict=True) if h is not None}
    exact = tr & np.array(
        [h is not None and (h, t) in val_keys for h, t in zip(hashes, texts, strict=True)]
    )
    fp = fingerprints(paths)
    near = np.zeros(len(items), dtype=bool)
    for i, _j in match_pairs(texts, *fp, np.flatnonzero(tr), np.flatnonzero(va)):
        near[i] = True
    near &= ~exact
    leaked = exact | near
    rate = float(leaked[tr].mean()) if tr.any() else 0.0
    return Finding(
        diagnostic="leakage",
        fired=rate > 0.005,
        fault_hint="F5",
        score=rate,
        summary=f"{int(leaked.sum())} train rows duplicate a val row "
        f"({int(exact.sum())} exact, {int(near.sum())} near)",
        rows=ctx.ids[leaked].tolist(),
        columns=["image", "text"] if leaked.any() else [],
        evidence={"exact": int(exact.sum()), "near": int(near.sum())},
    )


def _table_leakage(ctx: Context) -> Finding:
    """Without images: train rows whose features and label all equal a val row's.

    Coarse tables repeat naturally, so the rate must be well above how often val rows
    repeat each other."""
    cols = [c for c in ctx.contract.required_columns if c in ctx.ds.items.columns]
    cols = [c for c in cols if c != ctx.contract.id_column]
    key = pd.util.hash_pandas_object(ctx.ds.items[cols].astype(str), index=False).to_numpy()
    tr, va = ctx.mask("train"), ctx.mask("val")
    leaked = tr & np.isin(key, key[va])
    rate = float(leaked[tr].mean()) if tr.any() else 0.0
    natural = float(pd.Series(key[va]).duplicated(keep=False).mean()) if va.any() else 0.0
    fired = rate > 0.005 and rate > 3 * natural
    return Finding(
        diagnostic="leakage",
        fired=fired,
        fault_hint="F5",
        score=rate,
        summary=f"{int(leaked.sum())} train rows equal a val row in every column",
        rows=ctx.ids[leaked].tolist() if fired else [],
        columns=["table"] if fired else [],
        evidence={"exact": int(leaked.sum()), "val_self_duplicates": natural},
    )


# F6 drift ------------------------------------------------------------------------------
def _psi(a: pd.Series, b: pd.Series) -> float:
    """Population stability index of *a* (train) against *b* (val)."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        edges = np.unique(np.nanquantile(b.dropna(), np.linspace(0, 1, 11)))
        if len(edges) < 3:
            return 0.0
        a = pd.cut(a, edges, include_lowest=True).astype(str)
        b = pd.cut(b, edges, include_lowest=True).astype(str)
    pa = a.fillna("__na__").astype(str).value_counts(normalize=True)
    pb = b.fillna("__na__").astype(str).value_counts(normalize=True)
    keys = pa.index.union(pb.index)
    pa, pb = pa.reindex(keys).fillna(0) + 1e-4, pb.reindex(keys).fillna(0) + 1e-4
    return float(((pa - pb) * np.log(pa / pb)).sum())


def _domain_auc(x_tr: np.ndarray, x_va: np.ndarray, seed: int, n: int = 4000):
    rng = np.random.default_rng(seed)
    a = rng.choice(len(x_tr), min(n, len(x_tr)), replace=False)
    b = rng.choice(len(x_va), min(n, len(x_va)), replace=False)
    x = np.vstack([x_tr[a], x_va[b]])
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]
    x = PCA(n_components=min(32, x.shape[1]), random_state=seed).fit_transform(x)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(LogisticRegression(max_iter=500), x, y, cv=cv, method="predict_proba")
    return float(roc_auc_score(y, p[:, 1])), a[p[: len(a), 1] > 0.8]


def drift(ctx: Context, psi_limit: float = 0.2, auc_limit: float = 0.6) -> Finding:
    items = ctx.ds.items
    tr, va = ctx.mask("train"), ctx.mask("val")
    psi = {}
    for col in ctx.contract.tabular.columns:
        if col in items.columns:
            psi[col] = round(_psi(items.loc[tr, col], items.loc[va, col]), 4)
    auc, rows = {}, []
    if ctx.embeddings is not None:
        for m in ("image", "text"):
            emb = ctx.embeddings[m]
            present = np.abs(emb).sum(1) > 0
            a, b = tr & present, va & present
            if a.sum() > 50 and b.sum() > 50:
                auc[m], idx = _domain_auc(emb[a], emb[b], ctx.seed)
                if auc[m] > auc_limit:
                    rows += ctx.ids[a][idx].tolist()
    drifted = [c for c, v in psi.items() if v > psi_limit] + [
        m for m, v in auc.items() if v > auc_limit
    ]
    return Finding(
        diagnostic="drift",
        fired=bool(drifted),
        fault_hint="F6",
        score=max([*psi.values(), *(2 * (v - 0.5) for v in auc.values()), 0.0]),
        summary=", ".join(
            f"{c}: PSI {psi[c]:.2f}" if c in psi else f"{c}: train-vs-val AUC {auc[c]:.2f}"
            for c in drifted
        )
        or "ok",
        rows=sorted(set(rows)),
        columns=drifted,
        evidence={"psi": psi, "domain_auc": auc},
    )


# F8 shortcuts --------------------------------------------------------------------------
def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    table = pd.crosstab(x.fillna("__na__").astype(str), y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    n = table.to_numpy().sum()
    expected = table.sum(axis=1).to_numpy()[:, None] * table.sum(axis=0).to_numpy()[None, :] / n
    chi2 = ((table.to_numpy() - expected) ** 2 / expected).sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def shortcut(ctx: Context, gap_limit: float = 0.2) -> Finding:
    """A feature far more predictive of the label in train than in val.

    Tabular: Cramér's V(column, label) train vs val, plus values that exist only in train.
    Image: solid corner patches that differ from the background, concentrated in train
    and in a few classes (a watermark).
    """
    items = ctx.ds.items
    tr, va = ctx.mask("train"), ctx.mask("val")
    y = pd.Series(ctx.labels, index=items.index)
    cols, rows, gaps = [], [], {}
    for col in ctx.contract.tabular.categorical:
        if col not in items.columns:
            continue
        v_tr, v_va = _cramers_v(items.loc[tr, col], y[tr]), _cramers_v(items.loc[va, col], y[va])
        gaps[col] = round(v_tr - v_va, 3)
        if gaps[col] > gap_limit:
            cols.append(col)
            train_only = set(items.loc[tr, col].dropna()) - set(items.loc[va, col].dropna())
            rows += ctx.ids[tr & items[col].isin(train_only).to_numpy()].tolist()

    stats = _pixel_stats(ctx)
    visible_idx = np.flatnonzero(ctx.mask())
    stamp = ((stats["corner_dev"] > 40) & (stats["corner_std"] < 12)).to_numpy()
    is_tr = tr[visible_idx]
    rate_tr = float(stamp[is_tr].mean()) if is_tr.any() else 0.0
    rate_va = float(stamp[~is_tr].mean()) if (~is_tr).any() else 0.0
    stamp_v = 0.0
    if stamp[is_tr].sum() >= 20:
        lab = pd.Series(ctx.labels[visible_idx][is_tr])
        stamp_v = _cramers_v(pd.Series(stamp[is_tr]), lab)
    image_hit = rate_tr > 0.01 and rate_tr > 3 * rate_va and stamp_v > 0.2
    if image_hit:
        cols.append("image")
        rows += ctx.ids[visible_idx][stamp & is_tr].tolist()
    return Finding(
        diagnostic="shortcut",
        fired=bool(cols),
        fault_hint="F8",
        score=max([*gaps.values(), stamp_v if image_hit else 0.0, 0.0]),
        summary=", ".join(
            f"{c}: label association {gaps[c]:+.2f} higher in train"
            if c in gaps
            else f"corner stamps on {rate_tr:.1%} of train vs {rate_va:.1%} of val images"
            for c in cols
        )
        or "ok",
        rows=sorted(set(rows)),
        columns=cols,
        evidence={
            "cramers_v_gap": gaps,
            "stamp_rate_train": rate_tr,
            "stamp_rate_val": rate_va,
            "stamp_label_v": stamp_v,
        },
    )


DIAGNOSTICS: dict[str, Diagnostic] = {
    "schema_check": schema_check,
    "missing_modality": missing_modality,
    "class_balance": class_balance,
    "label_issues": label_issues,
    "image_quality": image_quality,
    "leakage": leakage,
    "drift": drift,
    "shortcut": shortcut,
}


def run_all(ctx: Context, names: list[str] | None = None) -> list[Finding]:
    out = []
    for name in names or list(DIAGNOSTICS):
        try:
            out.append(DIAGNOSTICS[name](ctx))
        except Exception as exc:  # one broken tool must not hide the others' findings
            out.append(
                Finding(
                    diagnostic=name,
                    fired=False,
                    fault_hint="unknown",
                    score=0.0,
                    summary=f"error: {type(exc).__name__}: {exc}",
                )
            )
    return out
