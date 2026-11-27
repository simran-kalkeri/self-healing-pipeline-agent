from __future__ import annotations

import numpy as np
import pytest

from shagent.baseline import run_baselines, to_markdown
from shagent.features.dataset import FeatureSet, SplitData
from shagent.models import make_model
from shagent.models.metrics import evaluate


def _synthetic_featureset(n=600, n_classes=3, seed=0) -> FeatureSet:
    """Image block carries the signal, text is weak, tabular is noise."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3, size=(n_classes, 16))
    splits = {}
    for name, size in (("train", n), ("val", n // 3), ("test", n // 3)):
        y = rng.integers(0, n_classes, size)
        splits[name] = SplitData(
            ids=np.arange(size),
            y=y,
            blocks={
                "image": (centers[y] + rng.normal(0, 1, (size, 16))).astype(np.float32),
                "text": (0.3 * centers[y][:, :4] + rng.normal(0, 1, (size, 4))).astype(np.float32),
                "tabular": rng.normal(0, 1, (size, 3)).astype(np.float32),
            },
        )
    return FeatureSet(classes=[f"c{i}" for i in range(n_classes)], splits=splits)


@pytest.mark.parametrize("kind", ["mlp", "lgbm"])
def test_models_learn_and_return_probabilities(kind):
    fs = _synthetic_featureset()
    tr, va, te = fs.splits["train"], fs.splits["val"], fs.splits["test"]
    model = make_model(kind, n_classes=3, seed=0)
    model.fit(tr.blocks, tr.y, va.blocks, va.y)
    proba = model.predict_proba(te.blocks)
    assert proba.shape == (len(te.y), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert evaluate(te.y, proba, fs.classes)["macro_f1"] > 0.9


def test_mlp_is_deterministic_for_a_seed():
    fs = _synthetic_featureset()
    tr, va = fs.splits["train"], fs.splits["val"]
    p1 = make_model("mlp", 3, seed=7).fit(tr.blocks, tr.y, va.blocks, va.y).predict_proba(va.blocks)
    p2 = make_model("mlp", 3, seed=7).fit(tr.blocks, tr.y, va.blocks, va.y).predict_proba(va.blocks)
    np.testing.assert_allclose(p1, p2, atol=1e-6)


def test_unknown_model_kind_raises():
    with pytest.raises(ValueError):
        make_model("svm", 3)


def test_baseline_ablations_and_test_only_for_full_models():
    fs = _synthetic_featureset(n=300)
    ablations = {"all": ("image", "text", "tabular"), "tabular": ("tabular",)}
    result = run_baselines(fs, models=("mlp",), ablations=ablations, seeds=(0, 1))
    runs = result["runs"]
    assert len(runs) == 4
    assert all(("test" in r) == (r["modalities"] == "all") for r in runs)
    summary = {s["modalities"]: s for s in result["summary"]}
    # pure-noise tabular block should be far worse than all modalities
    assert summary["all"]["val_macro_f1_mean"] > summary["tabular"]["val_macro_f1_mean"] + 0.3
    assert "| mlp | all |" in to_markdown(result)
