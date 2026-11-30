"""Every injector records true ground truth, never touches test, and is found by its diagnostic."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from world import CLASSES
from world import context as _context

from shagent.diagnostics import Context, run_all
from shagent.diagnostics.checks import DIAGNOSTICS
from shagent.faults import inject


def _recall(found, truth) -> float:
    truth = set(truth)
    return len(truth & set(found)) / len(truth) if truth else 1.0


def _precision(found, truth) -> float:
    found = set(found)
    return len(found & set(truth)) / len(found) if found else 0.0


def test_clean_data_raises_no_alarms(world):
    findings = run_all(_context(*world))
    fired = {f.diagnostic: f.summary for f in findings if f.fired}
    assert fired == {}
    assert not any(f.summary.startswith("error") for f in findings)


CASES = [
    # code, params, diagnostic, min recall, min precision (None = check columns only)
    ("F1", {"rate": 0.2}, "label_issues", 0.6, 0.5),
    # JPEG artefacts need real 60x80 photos to measure; the real-data bench covers them
    ("F2", {"rate": 0.25, "kinds": ("blur", "noise", "blank")}, "image_quality", 0.9, 0.9),
    ("F3", {"modality": "text", "rate": 0.4}, "missing_modality", 1.0, 1.0),
    ("F3", {"modality": "image", "rate": 0.3}, "missing_modality", 1.0, 1.0),
    ("F4", {"n_classes": 1, "keep": 0.1}, "class_balance", None, None),
    ("F5", {"rate": 0.2}, "leakage", 0.9, 0.8),  # + a couple of natural dups
    ("F6", {"kind": "subpopulation", "column": "gender", "value": "Women"}, "drift", None, None),
    ("F6", {"kind": "colour_cast", "rate": 0.5}, "drift", None, None),
    ("F7", {"kind": "rename"}, "schema_check", None, None),
    ("F7", {"kind": "type", "column": "year"}, "schema_check", None, None),
    ("F7", {"kind": "null", "column": "usage"}, "schema_check", None, None),
    ("F8", {"kind": "tabular", "column": "usage"}, "shortcut", 0.9, 0.9),
    ("F8", {"kind": "image", "n_classes": 2}, "shortcut", 0.9, 0.9),
]


@pytest.mark.parametrize(("code", "params", "diagnostic", "min_recall", "min_precision"), CASES)
def test_fault_is_found_by_its_diagnostic(
    world, code, params, diagnostic, min_recall, min_precision
):
    ds, contract, classes = world
    before = ds.items.copy()
    broken, truth = inject(code, ds, contract, seed=1, **params)

    # the clean dataset is untouched and the locked test split is never modified
    pd.testing.assert_frame_equal(ds.items, before)
    test_ids = set(ds.ids_in("test"))
    assert test_ids == set(broken.ids_in("test"))
    clean_test = before[before["id"].isin(test_ids)].set_index("id").sort_index()
    if code != "F7":  # schema faults model an upstream export change, so they hit every row
        broken_test = broken.items[broken.items["id"].isin(test_ids)].set_index("id").sort_index()
        pd.testing.assert_frame_equal(
            broken_test[clean_test.columns], clean_test, check_dtype=False
        )
        assert not set(truth.rows) & test_ids

    ctx = _context(broken, contract, classes)
    finding = DIAGNOSTICS[diagnostic](ctx)
    assert finding.fired, finding.summary
    if truth.columns and diagnostic in ("drift", "schema_check", "shortcut", "missing_modality"):
        assert set(truth.columns) & set(finding.columns), (truth.columns, finding.columns)
    if truth.classes and diagnostic == "class_balance":
        assert set(truth.classes) <= set(finding.classes)
    if min_recall is not None:
        assert _recall(finding.rows, truth.rows) >= min_recall, finding.summary
        assert _precision(finding.rows, truth.rows) >= min_precision, finding.summary


def test_injection_is_reproducible(world):
    ds, contract, _ = world
    a, ta = inject("F1", ds, contract, seed=3)
    b, tb = inject("F1", ds, contract, seed=3)
    assert ta.rows == tb.rows
    pd.testing.assert_frame_equal(a.items, b.items)


def test_confusable_label_noise_stays_in_parent_category(world):
    ds, contract, _ = world
    broken, truth = inject("F1", ds, contract, seed=2, rate=0.3, mode="confusable")
    parent = {c: p for c, (p, _, _) in CLASSES.items()}
    new = broken.items.set_index("id")["articleType"]
    for item_id, old in truth.details["original_labels"].items():
        assert new[item_id] != old and parent[new[item_id]] == parent[old]


def test_schema_check_suggests_the_renamed_column(world):
    ds, contract, classes = world
    broken, _ = inject("F7", ds, contract, kind="rename", column="baseColour")
    finding = DIAGNOSTICS["schema_check"](Context(broken, contract, classes))
    assert finding.evidence["rename_suggestions"] == {"baseColour": "base_colour"}


def test_missing_modality_becomes_zero_vector_not_a_crash(world):
    ds, contract, classes = world
    broken, truth = inject("F3", ds, contract, modality="image", rate=0.3)
    emb = _context(broken, contract, classes).embeddings
    missing = broken.items["id"].isin(truth.rows).to_numpy()
    assert np.all(emb["image"][missing] == 0) and np.all(np.abs(emb["image"][~missing]).sum(1) > 0)


def test_bench_runs_and_reports(world):
    from shagent.fault_bench import run_bench, to_markdown

    ds, contract, classes = world

    def embed(d):
        return _context(d, contract, classes).embeddings

    result = run_bench(ds, contract, classes, embed, only=["F3", "F7"], seed=0, train=True)
    names = [r["scenario"] for r in result["scenarios"]]
    assert names[0] == "clean" and any(n.startswith("F7") for n in names)
    rename = next(r for r in result["scenarios"] if r["scenario"] == "F7 column renamed")
    assert "crashed" in rename and rename["detected"]
    import json

    from shagent.fault_bench import _jsonable

    json.dumps(_jsonable(result))  # ground truth holds numpy ids as dict keys
    md = to_markdown(result)
    assert "pipeline crashed" in md and "| F3 missing text 40% |" in md
