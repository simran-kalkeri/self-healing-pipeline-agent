"""Every injector records true ground truth, never touches test, and is found by its diagnostic."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from shagent.data.contract import Contract
from shagent.data.splits import make_splits
from shagent.diagnostics import Context, run_all
from shagent.diagnostics.checks import DIAGNOSTICS
from shagent.faults import Dataset, inject

# 4 classes; Shirts/Tshirts and Casual/Sports Shoes share a parent category (for F1)
CLASSES = {
    "Shirts": ("Topwear", (200, 40, 40), "rect"),
    "Tshirts": ("Topwear", (40, 160, 40), "ellipse"),
    "Casual Shoes": ("Shoes", (40, 40, 200), "rect"),
    "Sports Shoes": ("Shoes", (200, 160, 40), "ellipse"),
}
N_PER_CLASS = 90


def _product_photo(colour, shape, rng) -> Image.Image:
    """60x80 product on a white background, like the real dataset."""
    im = Image.new("RGB", (60, 80), (255, 255, 255))
    d = ImageDraw.Draw(im)
    box = [12 + int(rng.integers(-3, 4)), 15 + int(rng.integers(-3, 4)), 48, 66]
    jitter = tuple(int(np.clip(c + rng.integers(-25, 25), 0, 255)) for c in colour)
    (d.rectangle if shape == "rect" else d.ellipse)(box, fill=jitter, outline=(20, 20, 20))
    for _ in range(6):  # texture so blur/noise change the image statistics
        x, y = int(rng.integers(16, 44)), int(rng.integers(20, 60))
        d.line([x, y, x + 6, y + int(rng.integers(-4, 5))], fill=(30, 30, 30), width=1)
    return im


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("world")
    (base / "images").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for k, (cls, (parent, colour, shape)) in enumerate(CLASSES.items()):
        for j in range(N_PER_CLASS):
            item_id = 1000 * (k + 1) + j
            _product_photo(colour, shape, rng).save(base / f"images/{item_id}.jpg", quality=95)
            rows.append(
                {
                    "id": item_id,
                    "image_path": f"images/{item_id}.jpg",
                    "text": f"Brand{int(rng.integers(8))} {rng.choice(['Men', 'Women'])} "
                    f"{rng.choice(['Blue', 'Black', 'Red'])} style{k}{int(rng.integers(3))}",
                    "gender": rng.choice(["Men", "Women"]),
                    "baseColour": rng.choice(["Blue", "Black", "Red"]),
                    "usage": rng.choice(["Casual", "Sports"]),
                    "year": float(rng.integers(2011, 2018)),
                    "articleType": cls,
                    "subCategory": parent,
                }
            )
    items = pd.DataFrame(rows)
    contract = Contract.model_validate(
        {
            "name": "fashion-like",
            "id_column": "id",
            "target": {"column": "articleType"},
            "modalities": {"image": {"column": "image_path"}, "text": {"column": "text"}},
            "tabular": {"categorical": ["gender", "baseColour", "usage"], "numeric": ["year"]},
            "excluded_columns": [
                {"column": "subCategory", "reason": "parent of label"},
                {"column": "dup_group", "reason": "split grouping"},
            ],
            "max_null_fraction": {"default": 0.05, "text": 0.0, "image_path": 0.0},
        }
    )
    # same as the real pipeline: near-duplicate items are grouped so no group crosses splits
    from shagent.data.dedup import duplicate_groups

    groups = duplicate_groups(
        items["text"].str.lower().to_numpy(), [base / p for p in items["image_path"]]
    )
    items["dup_group"] = items["id"].to_numpy()[groups]
    splits = make_splits(items, "id", "articleType", group_column="dup_group")
    return Dataset(items, splits, base), contract, sorted(CLASSES)


def fake_image_encoder(paths):
    out = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGB").resize((6, 8)), dtype=np.float32) / 255
        v = arr.reshape(-1)
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return np.stack(out)


def fake_text_encoder(texts):
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def _context(ds, contract, classes) -> Context:
    from shagent.features.embed import embed_items

    emb = embed_items(
        ds.items,
        ds.base_dir,
        fake_image_encoder,
        fake_text_encoder,
        cache_root=ds.base_dir / "cache",
        model_tag="fake",
    )
    return Context(ds, contract, classes, emb)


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
