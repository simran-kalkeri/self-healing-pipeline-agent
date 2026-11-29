"""Clean-data baselines: every model x modality subset, on several seeds.

Modality ablations are scored on val only. The locked test set is scored once
per seed for the full-modality models; that number is the clean reference
(F1_clean) the benchmark later uses to compute how much of a fault's damage
the agent recovered.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from shagent import config
from shagent.features.dataset import MODALITIES, FeatureSet
from shagent.models import make_model
from shagent.models.metrics import evaluate

ABLATIONS: dict[str, tuple[str, ...]] = {
    "all": MODALITIES,
    "image": ("image",),
    "text": ("text",),
    "tabular": ("tabular",),
    "image+tabular": ("image", "tabular"),
}


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=config.ROOT,
        ).stdout.strip()
    except Exception:
        return "unknown"


def run_baselines(
    fs: FeatureSet,
    models: tuple[str, ...] = ("mlp", "lgbm"),
    ablations: dict[str, tuple[str, ...]] = ABLATIONS,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict:
    tr, va, te = fs.splits["train"], fs.splits["val"], fs.splits["test"]
    runs = []
    for kind in models:
        for ab_name, mods in ablations.items():
            for seed in seeds:
                t0 = time.perf_counter()
                model = make_model(kind, n_classes=len(fs.classes), seed=seed)
                model.fit(tr.select(mods), tr.y, va.select(mods), va.y)
                row = {
                    "model": kind,
                    "modalities": ab_name,
                    "seed": seed,
                    "val": evaluate(va.y, model.predict_proba(va.select(mods)), fs.classes),
                    "fit_seconds": round(time.perf_counter() - t0, 2),
                }
                if ab_name == "all":
                    row["test"] = evaluate(te.y, model.predict_proba(te.select(mods)), fs.classes)
                runs.append(row)
                print(
                    f"[baseline] {kind:4s} {ab_name:14s} seed={seed} "
                    f"val_macro_f1={row['val']['macro_f1']:.4f}"
                    + (f" test_macro_f1={row['test']['macro_f1']:.4f}" if "test" in row else "")
                    + f" ({row['fit_seconds']}s)"
                )
    return {
        "meta": {
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "dataset": config.HF_DATASET,
            "revision": config.HF_REVISION,
            "embedding_model": f"{config.CLIP_MODEL}/{config.CLIP_PRETRAINED}",
            "classes": fs.classes,
            "split_sizes": {k: int(len(v.y)) for k, v in fs.splits.items()},
            "feature_dims": fs.dims,
            "seeds": list(seeds),
        },
        "runs": runs,
        "summary": summarize(runs),
    }


def summarize(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        groups.setdefault((r["model"], r["modalities"]), []).append(r)
    out = []
    for (kind, ab), rows in groups.items():
        val = np.array([r["val"]["macro_f1"] for r in rows])
        entry = {
            "model": kind,
            "modalities": ab,
            "val_macro_f1_mean": float(val.mean()),
            "val_macro_f1_std": float(val.std()),
        }
        if "test" in rows[0]:
            test = np.array([r["test"]["macro_f1"] for r in rows])
            acc = np.array([r["test"]["accuracy"] for r in rows])
            entry.update(
                test_macro_f1_mean=float(test.mean()),
                test_macro_f1_std=float(test.std()),
                test_accuracy_mean=float(acc.mean()),
            )
        out.append(entry)
    return out


def to_markdown(result: dict) -> str:
    meta = result["meta"]
    lines = [
        "# Clean baseline",
        "",
        f"Dataset `{meta['dataset']}` @ `{meta['revision'][:10]}`, "
        f"{len(meta['classes'])} classes, splits {meta['split_sizes']}.",
        f"Embeddings: `{meta['embedding_model']}`. Seeds: {meta['seeds']}. "
        f"Commit `{meta['git_commit']}`.",
        "",
        "Macro-F1, mean ± std over seeds. Test is the locked split, scored only for "
        "full-modality models.",
        "",
        "| Model | Modalities | Val macro-F1 | Test macro-F1 | Test accuracy |",
        "|---|---|---|---|---|",
    ]
    for s in result["summary"]:
        test = (
            f"{s['test_macro_f1_mean']:.4f} ± {s['test_macro_f1_std']:.4f}"
            if "test_macro_f1_mean" in s
            else "—"
        )
        acc = f"{s['test_accuracy_mean']:.4f}" if "test_accuracy_mean" in s else "—"
        lines.append(
            f"| {s['model']} | {s['modalities']} | "
            f"{s['val_macro_f1_mean']:.4f} ± {s['val_macro_f1_std']:.4f} | {test} | {acc} |"
        )
    return "\n".join(lines) + "\n"


def save(result: dict, results_dir: Path = config.RESULTS_DIR) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "baseline_clean.json").write_text(json.dumps(result, indent=2), "utf-8")
    (results_dir / "baseline_clean.md").write_text(to_markdown(result), "utf-8")
    print(f"[baseline] wrote {results_dir / 'baseline_clean.md'}")
