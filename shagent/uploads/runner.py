"""Runs inside the sandbox, next to the user's ``user_pipeline.py``. Never imported by us.

Standalone on purpose: it may only use numpy and pandas. It runs the adapter

    preprocess(df, fit, state) -> (df, state)
    train(train_df, val_df, config) -> model
    predict(model, df) -> class probabilities, one column per config["classes"]

and checks it for leaks by *behaviour*, not by reading the code: change something that must
not matter, and see whether the output changes. Test labels never enter the sandbox.
"""

import copy
import importlib.util
import json
import pickle
import sys
import traceback

import numpy as np
import pandas as pd

cfg = json.load(open("config.json"))
TARGET, CLASSES = cfg["target"], cfg["classes"]
findings, result = [], {"stage": "import"}


def add(check, summary, detail=""):
    findings.append({"check": check, "summary": summary, "detail": detail[-3000:]})


def finish(ok):
    result.update(ok=ok, findings=findings)
    json.dump(result, open("result.json", "w"))
    sys.exit(0)


def crash(stage):
    tb = traceback.format_exc().replace("/work/", "")
    last = tb.strip().splitlines()[-1]
    add("crash", f"{stage} crashed: {last[:300]}", tb)
    finish(False)


def features(df):
    return df.drop(columns=[TARGET], errors="ignore").reset_index(drop=True)


def same(a, b):
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x.astype(float), y.astype(float), rtol=1e-6, equal_nan=True):
                return False
        elif not (x.astype(str).to_numpy() == y.astype(str).to_numpy()).all():
            return False
    return True


def changed(a, b):
    return [c for c in a.columns if c in b.columns and not same(a[[c]], b[[c]])][:5]


def snapshot(state):
    try:
        return pickle.dumps(state)
    except Exception:
        return repr(state).encode()


def check_out(df, n, stage):
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{stage} must return a DataFrame, got {type(df).__name__}")
    if len(df) != n:
        raise ValueError(f"{stage} returned {len(df)} rows for {n} input rows")
    return df


def proba(model, df, n):
    p = np.asarray(up.predict(model, df), dtype=float)
    if p.shape != (n, len(CLASSES)):
        raise ValueError(
            f"predict must return shape ({n}, {len(CLASSES)}), one column per class in "
            f"config['classes'], got {p.shape}"
        )
    if not np.isfinite(p).all():
        raise ValueError("predict returned NaN or infinite values")
    return p


train, val, test = (pd.read_parquet(f"{s}.parquet") for s in ("train", "val", "test"))
try:
    spec = importlib.util.spec_from_file_location("user_pipeline", "user_pipeline.py")
    up = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(up)
    for fn in ("preprocess", "train", "predict"):
        if not callable(getattr(up, fn, None)):
            raise AttributeError(f"user_pipeline.py must define {fn}()")
except BaseException:
    crash("importing user_pipeline.py")

try:
    result["stage"] = "preprocess"
    out, state = up.preprocess(train.copy(), True, {})
    tr = check_out(out, len(train), "preprocess(train)")
    fitted = snapshot(state)
    out, state2 = up.preprocess(val.copy(), False, copy.deepcopy(state))
    va = check_out(out, len(val), "preprocess(val)")
except BaseException:
    crash("preprocess")

try:  # leak checks: each changes something the output must not depend on
    if snapshot(state2) != fitted:
        add("refit_on_eval", "preprocess(fit=False) changes its state: it is fitted again on "
            "validation or test rows")  # fmt: skip
    half = val.iloc[: max(1, len(val) // 2)]
    part, _ = up.preprocess(half.copy(), False, copy.deepcopy(state))
    a, b = features(va).iloc[: len(half)], features(part)
    if not same(a, b):
        add("batch_statistics", "preprocess(fit=False) gives a row a different result depending "
            f"on the other rows in the batch (columns {changed(a, b)}): it uses statistics of "
            "the evaluation data")  # fmt: skip
    if TARGET in val.columns:
        rng = np.random.default_rng(0)
        shuffled = val.copy()
        shuffled[TARGET] = rng.permutation(val[TARGET].to_numpy())
        out, _ = up.preprocess(shuffled, False, copy.deepcopy(state))
        if not same(features(va), features(out)):
            add("target_leak", "preprocess builds features from the target of the rows it is "
                f"given (columns {changed(features(va), features(out))})")  # fmt: skip
except BaseException:
    crash("preprocess on part of the validation data")

for c in features(tr).columns if TARGET in train.columns else []:
    x, y = tr[c].reset_index(drop=True).astype(str), train[TARGET].reset_index(drop=True)
    if x.nunique() == y.nunique() and len(pd.DataFrame({"x": x, "y": y}).drop_duplicates()) == (
        y.nunique()
    ):
        add("feature_equals_target", f"feature {c!r} is a one-to-one copy of the target")

try:
    result["stage"] = "train"
    model = up.train(tr.copy(), va.copy(), {"target": TARGET, "classes": CLASSES, "seed": 42})
except BaseException:
    crash("train")
try:
    result["stage"] = "predict"
    p_val = proba(model, va.copy(), len(va))
    if TARGET in va.columns:
        blind = va.copy()
        blind[TARGET] = np.random.default_rng(0).permutation(va[TARGET].to_numpy())
        if not np.allclose(p_val, proba(model, blind, len(va)), atol=1e-6):
            add("target_leak", "predict reads the target column: its output changes when the "
                "labels are shuffled")  # fmt: skip
    te, _ = up.preprocess(test.copy(), False, copy.deepcopy(state))
    p_test = proba(model, check_out(te, len(test), "preprocess(test)"), len(test))
except BaseException:
    crash("predict")

np.save("p_val.npy", p_val)
np.save("p_test.npy", p_test)
result["stage"] = "done"
finish(True)
