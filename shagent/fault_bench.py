"""Week 2 bench: inject each known fault into the real dataset, measure the damage,
and check that the matching diagnostic finds it.

For every scenario:
  1. inject the fault (train/val only; the locked test split stays clean),
  2. embed the changed content (everything else comes from the cache),
  3. run all diagnostics and score the expected one against the ground truth,
  4. train the fusion MLP on the broken data and score it on the clean test split.

    python -m shagent.cli bench-detect            # all scenarios
    python -m shagent.cli bench-detect --only F1 F2
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable

import numpy as np

from shagent import config
from shagent.data.contract import Contract
from shagent.diagnostics import Context, run_all
from shagent.faults import Dataset, inject
from shagent.features.dataset import build_feature_set
from shagent.models import make_model
from shagent.models.metrics import evaluate

# name, fault code, params, diagnostic expected to catch it
SCENARIOS: list[tuple[str, str | None, dict, str | None]] = [
    ("clean", None, {}, None),
    ("F1 label noise 20%", "F1", {"rate": 0.2}, "label_issues"),
    ("F2 corrupt images 25%", "F2", {"rate": 0.25}, "image_quality"),
    ("F3 missing text 40%", "F3", {"modality": "text", "rate": 0.4}, "missing_modality"),
    ("F3 missing image 30%", "F3", {"modality": "image", "rate": 0.3}, "missing_modality"),
    ("F4 3 classes at 5%", "F4", {}, "class_balance"),
    ("F5 val->train leak 10%", "F5", {}, "leakage"),
    ("F6 drop 90% of women (train)", "F6", {"kind": "subpopulation"}, "drift"),
    ("F6 colour cast 30% (train)", "F6", {"kind": "colour_cast", "rate": 0.3}, "drift"),
    ("F7 column renamed", "F7", {"kind": "rename"}, "schema_check"),
    ("F7 year as text", "F7", {"kind": "type", "column": "year"}, "schema_check"),
    ("F7 usage all null", "F7", {"kind": "null", "column": "usage"}, "schema_check"),
    ("F8 leaked usage codes", "F8", {"kind": "tabular"}, "shortcut"),
    ("F8 watermark 6 classes", "F8", {"kind": "image"}, "shortcut"),
]


def _scenario_key(name: str) -> str:
    return name.split()[0] if name != "clean" else "clean"


def _pr(found, truth) -> tuple[float, float]:
    found, truth = set(found), set(truth)
    if not truth:
        return float("nan"), float("nan")
    recall = len(found & truth) / len(truth)
    precision = len(found & truth) / len(found) if found else 0.0
    return recall, precision


def _train_and_score(ds: Dataset, contract: Contract, classes, emb, seed: int) -> dict:
    """Fusion MLP on all modalities; returns val (possibly broken) and clean-test macro-F1."""
    try:
        fs = build_feature_set(ds.items, ds.splits, emb, contract, classes)
    except Exception as exc:  # e.g. renamed/retyped column: the old pipeline just crashes
        return {"crashed": f"{type(exc).__name__}: {str(exc)[:120]}"}
    tr, va, te = fs.splits["train"], fs.splits["val"], fs.splits["test"]
    model = make_model("mlp", len(classes), seed=seed).fit(tr.blocks, tr.y, va.blocks, va.y)
    return {
        "val_macro_f1": evaluate(va.y, model.predict_proba(va.blocks), classes)["macro_f1"],
        "test_macro_f1": evaluate(te.y, model.predict_proba(te.blocks), classes)["macro_f1"],
    }


def run_bench(
    ds: Dataset,
    contract: Contract,
    classes: list[str],
    embed: Callable[[Dataset], dict],
    only: list[str] | None = None,
    seed: int = 42,
    train: bool = True,
) -> dict:
    results = []
    for name, code, params, expected in SCENARIOS:
        if only and _scenario_key(name) not in only and name != "clean":
            continue
        t0 = time.time()
        if code is None:
            broken, truth = ds, None
        else:
            broken, truth = inject(code, ds, contract, seed=seed, **params)
        emb = embed(broken)
        findings = run_all(Context(broken, contract, classes, emb, seed=seed))
        by_name = {f.diagnostic: f for f in findings}
        row = {
            "scenario": name,
            "fault": code,
            "params": params,
            "expected": expected,
            "fired": sorted(f.diagnostic for f in findings if f.fired),
            "findings": [
                f.model_dump(exclude={"rows"}) | {"n_rows": len(f.rows)} for f in findings
            ],
            "truth": truth.to_dict() if truth else None,
        }
        if expected:
            f = by_name[expected]
            recall, precision = _pr(f.rows, truth.rows)
            row |= {
                "detected": f.fired,
                "row_recall": recall,
                "row_precision": precision,
                "column_hit": bool(set(truth.columns) & set(f.columns)) if truth.columns else None,
                "class_hit": bool(set(truth.classes) <= set(f.classes)) if truth.classes else None,
                "expected_summary": f.summary,
            }
        if train:
            row |= _train_and_score(broken, contract, classes, emb, seed)
        row["seconds"] = round(time.time() - t0, 1)
        print(
            f"[bench] {name:32s} fired={row['fired']} "
            f"test_f1={row.get('test_macro_f1', row.get('crashed'))} ({row['seconds']}s)"
        )
        results.append(row)
    return {"seed": seed, "scenarios": results}


def _fmt(v, pct=False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "**no**"
    return f"{v:.0%}" if pct else f"{v:.4f}"


def _row_level(r: dict) -> bool:
    """Faults that change specific rows. Schema, imbalance and subpopulation faults are
    about a column or a class (dropped rows cannot be "found"), so they are scored there."""
    return r["fault"] in {"F1", "F2", "F3", "F5", "F8"} or r["params"].get("kind") == "colour_cast"


def _located(r: dict) -> str:
    truth = r.get("truth") or {}
    if r.get("class_hit") is not None and not _row_level(r):
        return f"classes {'✓' if r['class_hit'] else '✗'} ({', '.join(truth['classes'])})"
    if r.get("column_hit") is not None:
        return f"{', '.join(truth['columns'])} {'✓' if r['column_hit'] else '✗'}"
    return "—"


def to_markdown(result: dict) -> str:
    rows = result["scenarios"]
    clean = next((r for r in rows if r["scenario"] == "clean"), None)
    clean_f1 = clean.get("test_macro_f1") if clean else None
    out = [
        "# Fault bench: impact and detection (known faults F1–F8)",
        "",
        f"One injection per scenario (seed {result['seed']}). Faults touch train/val only; the "
        "model is a fusion MLP on all modalities, scored on the locked clean test split.",
        "*Located*: the tool named the broken column/modality or class. Row recall/precision "
        "are over the row ids recorded by the injector (only for faults that change rows).",
        "",
        "| Scenario | Test macro-F1 | Δ vs clean | Expected tool | Detected | Located "
        "| Row recall | Row precision | Other tools that fired |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    clean_fired = set(clean["fired"]) if clean else set()
    for r in rows:
        f1 = r.get("test_macro_f1")
        if "crashed" in r:
            f1_txt, delta = "pipeline crashed", "—"
        else:
            f1_txt = _fmt(f1)
            delta = f"{f1 - clean_f1:+.4f}" if f1 is not None and clean_f1 is not None else "—"
        others = [d for d in r["fired"] if d != r["expected"]]
        out.append(
            f"| {r['scenario']} | {f1_txt} | {delta if r['fault'] else '—'} | "
            f"{r['expected'] or '—'} | {_fmt(r.get('detected')) if r['expected'] else '—'} | "
            f"{_located(r)} | "
            f"{_fmt(r.get('row_recall'), True) if _row_level(r) else '—'} | "
            f"{_fmt(r.get('row_precision'), True) if _row_level(r) else '—'} | "
            f"{', '.join(others) or '—'} |"
        )
    out += ["", f"Tools that fire on clean data: {', '.join(sorted(clean_fired)) or 'none'}.", ""]
    out += ["## What each expected tool reported", ""]
    for r in rows:
        if r.get("expected_summary"):
            out.append(f"- **{r['scenario']}** — {r['expected_summary']}")
    return "\n".join(out) + "\n"


def _jsonable(obj):
    """numpy scalars (also as dict keys) -> plain Python, so json.dumps accepts them."""
    if isinstance(obj, dict):
        return {str(k.item() if hasattr(k, "item") else k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save(result: dict, stem: str = "fault_bench_detect") -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{stem}.json").write_text(
        json.dumps(_jsonable(result), indent=2, default=str), encoding="utf-8"
    )
    (config.RESULTS_DIR / f"{stem}.md").write_text(to_markdown(result), encoding="utf-8")
    print(f"[bench] wrote {config.RESULTS_DIR / f'{stem}.md'}")
