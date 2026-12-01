"""Repair actions (BUILD_PLAN section 7). Each one is a pure function

    repair(inp: RepairInput, params) -> (new Version, RepairResult)

and is registered in ``ACTIONS`` with typed params (so the policy chooses *how much*,
not just *what*), the diagnostics it addresses, and how its success is judged:

- ``resolve``: changes the data; success = the finding stops firing (and val F1 does
  not drop). DEDUPLICATE and REPAIR_SCHEMA are judged by the finding alone: removing
  leaked twins *lowers* the inflated val F1, and a crashed pipeline has no F1.
- ``mitigate``: changes how the model is trained; the finding keeps firing (the data
  is still imbalanced), so success = val F1 does not drop, and the finding is then
  marked as handled.
- ``model``: changes the model only; success = val F1 improves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from shagent.diagnostics.base import Context, Finding
from shagent.diagnostics.pixels import CORNER
from shagent.repairs.base import RepairResult, TrainConfig, Version, drop_rows, keep_classes


@dataclass
class RepairInput:
    version: Version
    ctx: Context  # the diagnosis of this version (holds cached intermediate results)
    findings: dict[str, Finding]
    train_fn: Callable[[Version], float] | None = None  # val macro-F1 of a version
    view: pd.DataFrame | None = None  # fault-agnostic per-row view (week 4)
    skills: object | None = None  # SkillLibrary, for reusing generated repairs


Kind = Literal["resolve", "mitigate", "model", "stop"]


class NoParams(BaseModel):
    pass


@dataclass
class ActionSpec:
    fn: Callable
    params: type[BaseModel]
    targets: tuple[str, ...]
    kind: Kind
    description: str
    judged_by_finding_only: bool = False


def _train_ids(v: Version) -> set:
    return set(v.ds.ids_in("train").tolist())


# F7 ------------------------------------------------------------------------------------
def repair_schema(inp: RepairInput, p: NoParams):
    """Map renamed columns back, cast numeric columns, drop columns that carry nothing.

    This is a fix to the ingestion step, so it applies to every row (test included),
    exactly as it would to new data arriving in production."""
    v, f = inp.version, inp.findings.get("schema_check")
    if f is None or not f.fired:
        return v, RepairResult(action="REPAIR_SCHEMA", skipped="no schema violations")
    ev = f.evidence
    items = v.ds.items.copy()
    contract = v.contract.model_copy(deep=True)
    changes = []
    renames = ev.get("rename_suggestions", {})
    if renames:
        items = items.rename(columns={new: old for old, new in renames.items()})
        changes += [f"renamed column {new!r} back to {old!r}" for old, new in renames.items()]
    for viol in ev.get("violations", []):
        col, check = viol["column"], viol["check"]
        if check == "dtype" and col in contract.tabular.numeric and col in items.columns:
            before = items[col].notna().sum()
            items[col] = pd.to_numeric(items[col], errors="coerce")
            lost = int(before - items[col].notna().sum())
            changes.append(f"cast {col!r} to numeric ({lost} unparseable values -> null)")
            if items[col].isna().mean() > contract.null_limit(col):
                in_train = items[v.ds.id_column].isin(_train_ids(v))
                median = float(items.loc[in_train, col].median())
                n_null = int(items[col].isna().sum())
                items[col] = items[col].fillna(median)
                changes.append(f"filled {n_null} nulls in {col!r} with the train median {median:g}")
        elif check in ("null_fraction", "missing_column") and col in contract.tabular.columns:
            if col in renames:
                continue
            frac = float(items[col].isna().mean()) if col in items.columns else 1.0
            if check == "missing_column" or frac > 0.5:
                contract.tabular.categorical = [c for c in contract.tabular.categorical if c != col]
                contract.tabular.numeric = [c for c in contract.tabular.numeric if c != col]
                changes.append(f"dropped feature {col!r} ({frac:.0%} null: no signal left)")
    if not changes:
        return v, RepairResult(action="REPAIR_SCHEMA", skipped="no known fix for these violations")
    ds = v.ds.copy()
    ds.items = items
    return v.child(ds=ds, contract=contract), RepairResult(
        action="REPAIR_SCHEMA", changes=changes, rows_changed=len(items)
    )


# F5 ------------------------------------------------------------------------------------
def deduplicate(inp: RepairInput, p: NoParams):
    """Remove train rows that duplicate a val row (they leak val into training)."""
    v, f = inp.version, inp.findings.get("leakage")
    ids = sorted(set(f.rows) & _train_ids(v)) if f else []
    if not ids:
        return v, RepairResult(action="DEDUPLICATE", skipped="no leaked rows")
    ids = ids[: v.drop_budget()]
    new = v.child(ds=drop_rows(v.ds, ids))
    return new, RepairResult(
        action="DEDUPLICATE",
        changes=[f"removed {len(ids)} train rows that duplicate val rows"],
        rows_dropped=len(ids),
    )


# F1 ------------------------------------------------------------------------------------
class RelabelParams(BaseModel):
    mode: Literal["relabel", "drop", "hybrid"] = "hybrid"
    min_confidence: float = Field(0.6, ge=0.3, le=0.99)


def relabel_or_drop_noisy(inp: RepairInput, p: RelabelParams):
    """Confident-learning suspects: relabel when the out-of-fold model is confident,
    drop otherwise (``hybrid``), or apply one of the two to all of them."""
    v = inp.version
    sug = inp.ctx._cache.get("label_suggestions")
    if sug is None or sug.empty:
        return v, RepairResult(action="RELABEL_OR_DROP_NOISY", skipped="no label suspects")
    sug = sug[sug["id"].isin(_train_ids(v))]
    target = v.contract.target.column
    if p.mode == "relabel":
        relabel, drop = sug, sug.iloc[:0]
    elif p.mode == "drop":
        relabel, drop = sug.iloc[:0], sug
    else:
        confident = sug["confidence"] >= p.min_confidence
        relabel, drop = sug[confident], sug[~confident]
    drop_ids = keep_classes(
        v.ds, target, drop.sort_values("confidence")["id"].tolist()[: v.drop_budget()]
    )
    ds = v.ds.copy()
    new_label = relabel.set_index("id")["suggested"]
    hit = ds.items[ds.id_column].isin(new_label.index)
    ds.items.loc[hit, target] = ds.items.loc[hit, ds.id_column].map(new_label).to_numpy()
    ds = drop_rows(ds, drop_ids)
    return v.child(ds=ds), RepairResult(
        action="RELABEL_OR_DROP_NOISY",
        changes=[
            f"relabelled {int(hit.sum())} train rows (out-of-fold confidence >= "
            f"{p.min_confidence:.2f})"
            if p.mode == "hybrid"
            else f"relabelled {int(hit.sum())}",
            f"dropped {len(drop_ids)} low-confidence suspects",
        ],
        rows_changed=int(hit.sum()),
        rows_dropped=len(drop_ids),
    )


# F2 / F8-image -------------------------------------------------------------------------
def _null_images(v: Version, ids, action: str, why: str):
    ids = sorted(set(ids) & _train_ids(v))
    if not ids:
        return v, RepairResult(action=action, skipped="no flagged train images")
    ds = v.ds.copy()
    col = v.contract.modalities["image"].column
    ds.items.loc[ds.items[ds.id_column].isin(ids), col] = None
    return v.child(ds=ds), RepairResult(
        action=action,
        changes=[
            f"removed the image of {len(ids)} train rows ({why}); they train on text "
            "and tabular only"
        ],
        rows_changed=len(ids),
    )


def _clean_corners(v: Version, ids, action: str):
    """Paint the top-left corner patch with the background next to it and point the row
    at the cleaned copy: the stamp is gone, the product photo stays."""
    ids = sorted(set(ids) & _train_ids(v))
    if not ids:
        return v, RepairResult(action=action, skipped="no flagged train images")
    ds = v.ds.copy()
    col = v.contract.modalities["image"].column
    rel_dir = Path("repairs") / "corner_clean"
    (ds.base_dir / rel_dir).mkdir(parents=True, exist_ok=True)
    rows = ds.items[ds.id_column].isin(ids)
    new_paths = []
    for item_id, rel in zip(ds.items.loc[rows, ds.id_column], ds.items.loc[rows, col], strict=True):
        with Image.open(ds.base_dir / rel) as im:
            arr = np.asarray(im.convert("RGB")).copy()
        k = CORNER + 2  # a margin for JPEG ringing around the stamp
        ring = np.concatenate(
            [arr[:k, k : 2 * k].reshape(-1, 3), arr[k : 2 * k, :k].reshape(-1, 3)]
        )
        arr[:k, :k] = np.median(ring, axis=0).astype(np.uint8)
        out = rel_dir / f"{item_id}.jpg"
        Image.fromarray(arr).save(ds.base_dir / out, quality=95)
        new_paths.append(out.as_posix())
    ds.items.loc[rows, col] = new_paths
    return v.child(ds=ds), RepairResult(
        action=action,
        changes=[
            f"painted out the corner stamp on {len(ids)} train images (background "
            "colour); the rest of each photo is kept"
        ],
        rows_changed=len(ids),
    )


def drop_corrupt_images(inp: RepairInput, p: NoParams):
    f = inp.findings.get("image_quality")
    return _null_images(inp.version, f.rows if f else [], "DROP_CORRUPT_IMAGES", "corrupted")


# F3 ------------------------------------------------------------------------------------
class DropoutParams(BaseModel):
    rate: float = Field(0.25, ge=0.05, le=0.5)


def modality_dropout_training(inp: RepairInput, p: DropoutParams):
    v = inp.version
    cfg = v.config.model_copy(update={"modality_dropout": p.rate, "model": "mlp"})
    return v.child(config=cfg), RepairResult(
        action="MODALITY_DROPOUT_TRAINING",
        changes=[f"train the fusion MLP with modality dropout {p.rate:.2f}"],
    )


# F4 ------------------------------------------------------------------------------------
def class_weights(inp: RepairInput, p: NoParams):
    v = inp.version
    return v.child(config=v.config.model_copy(update={"class_weight": True})), RepairResult(
        action="CLASS_WEIGHTS", changes=["weight the loss by inverse class frequency (train)"]
    )


def resample_train_only(inp: RepairInput, p: NoParams):
    v = inp.version
    return v.child(config=v.config.model_copy(update={"oversample": True})), RepairResult(
        action="RESAMPLE_TRAIN_ONLY",
        changes=["oversample small classes in train to half the median class size"],
    )


# F6 ------------------------------------------------------------------------------------
class ReweightParams(BaseModel):
    clip: float = Field(10.0, ge=2.0, le=50.0)


def importance_reweight(inp: RepairInput, p: ReweightParams):
    """Weight train rows by p(val-like) / p(train-like).

    For a drifted tabular column this is the ratio of value frequencies in val and
    train; for drifted embeddings a train-vs-val logistic classifier gives the odds."""
    v, f, ctx = inp.version, inp.findings.get("drift"), inp.ctx
    if f is None or not f.fired:
        return v, RepairResult(action="IMPORTANCE_REWEIGHT", skipped="no drift")
    items = ctx.ds.items
    tr, va = ctx.mask("train"), ctx.mask("val")
    w = np.ones(int(tr.sum()))
    used = []
    for col in f.columns:
        if col in v.contract.tabular.categorical and col in items.columns:
            a = items.loc[tr, col].fillna("__na__").astype(str)
            b = items.loc[va, col].fillna("__na__").astype(str)
            ratio = b.value_counts(normalize=True) / a.value_counts(normalize=True)
            w *= a.map(ratio).fillna(1.0).to_numpy()
            used.append(col)
    emb_cols = [c for c in f.columns if c in ("image", "text")]
    if not used and emb_cols and ctx.embeddings is not None:
        x = np.hstack([ctx.embeddings[m] for m in emb_cols])
        x_tr, x_va = x[tr], x[va]
        both = np.vstack([x_tr, x_va])
        pca = PCA(n_components=min(32, both.shape[1]), random_state=ctx.seed).fit(both)
        z = pca.transform(both)
        lab = np.r_[np.zeros(len(x_tr)), np.ones(len(x_va))]
        clf = LogisticRegression(C=0.1, max_iter=500).fit(z, lab)
        prob = clf.predict_proba(z[: len(x_tr)])[:, 1]
        w *= prob / (1 - prob + 1e-6) * len(x_tr) / len(x_va)
        used += emb_cols
    if not used:
        return v, RepairResult(action="IMPORTANCE_REWEIGHT", skipped="no usable drifted feature")
    w = np.clip(w / w.mean(), 1 / p.clip, p.clip)
    weights = pd.Series(w / w.mean(), index=ctx.ids[tr])
    return v.child(sample_weights=weights), RepairResult(
        action="IMPORTANCE_REWEIGHT",
        changes=[
            f"importance weights from {', '.join(used)} (clipped at {p.clip:g}, "
            f"max weight {weights.max():.1f})"
        ],
        rows_changed=int((np.abs(weights - 1) > 0.05).sum()),
    )


# F8 ------------------------------------------------------------------------------------
class DropFeatureParams(BaseModel):
    column: str | None = None  # default: the first column the shortcut finding names
    mode: Literal["values", "column"] = "values"


def drop_feature(inp: RepairInput, p: DropFeatureParams):
    """Remove a shortcut. ``values``: blank only the flagged train-only values (for
    ``image``: paint out the stamp); ``column``: drop the tabular feature everywhere
    (for ``image``: remove the stamped images)."""
    v, f = inp.version, inp.findings.get("shortcut")
    col = p.column or (f.columns[0] if f and f.columns else None)
    if col is None:
        return v, RepairResult(action="DROP_FEATURE", skipped="no shortcut feature named")
    flagged = sorted(set(f.rows if f else []) & _train_ids(v))
    if col == "image":
        if p.mode == "values":
            return _clean_corners(v, flagged, "DROP_FEATURE")
        return _null_images(v, flagged, "DROP_FEATURE", "class-specific corner stamp")
    if col not in v.contract.tabular.columns:
        return v, RepairResult(action="DROP_FEATURE", skipped=f"{col!r} is not a feature")
    if p.mode == "values" and flagged:
        ds = v.ds.copy()
        ds.items.loc[ds.items[ds.id_column].isin(flagged), col] = None
        return v.child(ds=ds), RepairResult(
            action="DROP_FEATURE",
            changes=[
                f"blanked {col!r} on {len(flagged)} train rows whose value never "
                "appears in val (leaked codes)"
            ],
            rows_changed=len(flagged),
        )
    contract = v.contract.model_copy(deep=True)
    contract.tabular.categorical = [c for c in contract.tabular.categorical if c != col]
    contract.tabular.numeric = [c for c in contract.tabular.numeric if c != col]
    return v.child(contract=contract), RepairResult(
        action="DROP_FEATURE", changes=[f"dropped feature {col!r}"]
    )


# model-level ---------------------------------------------------------------------------
def switch_model(inp: RepairInput, p: NoParams):
    v = inp.version
    new = "lgbm" if v.config.model == "mlp" else "mlp"
    return v.child(config=v.config.model_copy(update={"model": new})), RepairResult(
        action="SWITCH_MODEL", changes=[f"model {v.config.model} -> {new}"]
    )


class TuneParams(BaseModel):
    n_trials: int = Field(3, ge=2, le=6)


_GRID = [
    {"lr": 3e-3, "hidden": 256, "dropout": 0.2},
    {"lr": 3e-4, "hidden": 512, "dropout": 0.3},
    {"lr": 1e-3, "hidden": 512, "dropout": 0.4},
    {"lr": 1e-3, "hidden": 128, "dropout": 0.1},
    {"lr": 2e-3, "hidden": 384, "dropout": 0.3},
    {"lr": 5e-4, "hidden": 256, "dropout": 0.2},
]


def tune_hyperparameters(inp: RepairInput, p: TuneParams):
    """A few MLP settings, each trained on train and scored on val; keep the best."""
    v = inp.version
    if inp.train_fn is None or v.config.model != "mlp":
        return v, RepairResult(action="TUNE_HYPERPARAMETERS", skipped="only tunes the MLP")
    best_cfg, best = v.config, inp.train_fn(v)
    tried = []
    for g in _GRID[: p.n_trials]:
        cfg = v.config.model_copy(update=g)
        score = inp.train_fn(v.child(config=cfg))
        tried.append(f"{g} -> {score:.4f}")
        if score > best:
            best_cfg, best = cfg, score
    return v.child(config=best_cfg), RepairResult(
        action="TUNE_HYPERPARAMETERS",
        changes=[
            f"tried {len(tried)} settings; kept lr={best_cfg.lr:g}, "
            f"hidden={best_cfg.hidden}, dropout={best_cfg.dropout:g}"
        ],
    )


def stop(inp: RepairInput, p: NoParams):
    return inp.version, RepairResult(action="STOP")


ACTIONS: dict[str, ActionSpec] = {
    "REPAIR_SCHEMA": ActionSpec(
        repair_schema,
        NoParams,
        ("schema_check",),
        "resolve",
        "map renamed columns back, cast numeric columns, drop all-null features",
        judged_by_finding_only=True,
    ),
    "DEDUPLICATE": ActionSpec(
        deduplicate,
        NoParams,
        ("leakage",),
        "resolve",
        "remove train rows that duplicate val rows",
        judged_by_finding_only=True,
    ),
    "RELABEL_OR_DROP_NOISY": ActionSpec(
        relabel_or_drop_noisy,
        RelabelParams,
        ("label_issues",),
        "resolve",
        "relabel confident label-noise suspects, drop the rest (train only)",
    ),
    "DROP_CORRUPT_IMAGES": ActionSpec(
        drop_corrupt_images,
        NoParams,
        ("image_quality",),
        "resolve",
        "remove corrupted train images; those rows use text + tabular",
    ),
    "DROP_FEATURE": ActionSpec(
        drop_feature,
        DropFeatureParams,
        ("shortcut",),
        "resolve",
        "remove a shortcut: blank leaked values / stamped images, or drop the column",
    ),
    "MODALITY_DROPOUT_TRAINING": ActionSpec(
        modality_dropout_training,
        DropoutParams,
        ("missing_modality",),
        "mitigate",
        "train with random modality dropout so missing inputs are handled",
    ),
    "CLASS_WEIGHTS": ActionSpec(
        class_weights,
        NoParams,
        ("class_balance",),
        "mitigate",
        "inverse-frequency class weights in the loss",
    ),
    "RESAMPLE_TRAIN_ONLY": ActionSpec(
        resample_train_only,
        NoParams,
        ("class_balance",),
        "mitigate",
        "oversample small classes inside train",
    ),
    "IMPORTANCE_REWEIGHT": ActionSpec(
        importance_reweight,
        ReweightParams,
        ("drift",),
        "mitigate",
        "weight train rows towards the val distribution",
    ),
    "SWITCH_MODEL": ActionSpec(switch_model, NoParams, (), "model", "MLP <-> LightGBM"),
    "TUNE_HYPERPARAMETERS": ActionSpec(
        tune_hyperparameters, TuneParams, (), "model", "small MLP hyperparameter search on val"
    ),
    "STOP": ActionSpec(stop, NoParams, (), "stop", "stop and write the final report"),
}


# week 4: generated repairs (LLM-written code, run in the sandbox) and escalation
from shagent.repairs.generated import GeneratedParams, generated_repair  # noqa: E402

ACTIONS["GENERATED_REPAIR"] = ActionSpec(
    generated_repair,
    GeneratedParams,
    ("profile_shift", "error_slices"),
    "resolve",
    "run repair code written for this problem (or a saved skill) in the sandbox",
)
ACTIONS["ESCALATE"] = ActionSpec(
    stop,
    NoParams,
    (),
    "stop",
    "stop and write an incident report for a human",
)


def apply(action: str, inp: RepairInput, params: dict | None = None):
    """Validate *params* against the action's schema (invalid values -> defaults)."""
    spec = ACTIONS[action]
    try:
        p = spec.params.model_validate(params or {})
    except Exception:
        p = spec.params()
    return spec.fn(inp, p)


__all__ = ["ACTIONS", "RepairInput", "TrainConfig", "apply"]
