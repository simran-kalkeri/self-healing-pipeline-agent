"""The user's own training code: behaviour checks, patches and whole jobs with code."""

import io
import json
import zipfile

import pandas as pd
import pytest

from shagent.uploads.build import build
from shagent.uploads.ingest import UploadError
from shagent.uploads.job import Options, PatchNeedsApproval, Progress, inspect, run_job
from shagent.uploads.propose import propose
from shagent.uploads.usercode import check_source, make_diff, propose_patch, run_code
from tests.test_uploads import embed, make_job, table

GOOD = """import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def preprocess(df, fit, state):
    out = df[["age", "amount", "label"]].copy()
    if fit:
        state = {"mean": out["amount"].mean(), "std": out["amount"].std()}
    out["amount"] = (out["amount"] - state["mean"]) / state["std"]
    return out, state


def train(train_df, val_df, config):
    y = train_df["label"].map({c: i for i, c in enumerate(config["classes"])})
    return LogisticRegression(max_iter=500).fit(train_df[["age", "amount"]], y)


def predict(model, df):
    return model.predict_proba(df[["age", "amount"]])
"""
RETURN, PROBA = "    return out, state\n", 'model.predict_proba(df[["age", "amount"]])'
BATCH = GOOD.replace("    if fit:", "    if True:")
LEAK = GOOD.replace(
    RETURN, "    out['amount'] = out['amount'] + 9 * (df['label'] == 'high')\n" + RETURN
)


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "process")
    df = table()
    return build(df, propose(df), tmp_path)


def checks(code, b):
    r = run_code(code, b.ds, b.contract, b.classes)
    return r, {f["check"] for f in r.findings}


def test_good_code_is_clean(built):
    r, _ = checks(GOOD, built)
    assert r.clean, r.findings
    assert r.val_f1 > 0.7 and r.test_f1 > 0.7


def test_leaks_are_found_by_behaviour(built):
    assert {"batch_statistics", "refit_on_eval"} <= checks(BATCH, built)[1]
    assert "target_leak" in checks(LEAK, built)[1]
    copy = GOOD.replace(RETURN, "    out['z'] = df['label']\n" + RETURN)
    assert "feature_equals_target" in checks(copy, built)[1]


@pytest.mark.parametrize(
    "old, new, match",
    [
        ("import numpy as np", "import nothing_here", "importing"),
        (RETURN, "    return out.head(3), state\n", "rows"),
        (PROBA, "np.ones(3)", "shape"),
        (PROBA, PROBA + " * np.nan", "NaN"),
    ],
)
def test_broken_code_is_reported(built, old, new, match):
    r, found = checks(GOOD.replace(old, new), built)
    assert not r.ok and found == {"crash"} and match in json.dumps(r.findings)


def test_test_labels_never_enter_the_sandbox(built):
    # predict sees the validation rows twice, then the test rows with one dummy label
    spy = GOOD.replace(
        "    return " + PROBA,
        "    if df['label'].nunique() == 1:\n        raise RuntimeError('ONE LABEL')\n"
        "    return " + PROBA,
    )
    assert "ONE LABEL" in json.dumps(checks(spy, built)[0].findings)


def test_user_code_needs_an_explicit_sandbox(built, monkeypatch):
    monkeypatch.delenv("SHAGENT_SANDBOX")
    r, _ = checks(GOOD, built)
    assert not r.ok and "Docker sandbox" in r.findings[0]["summary"]


@pytest.mark.parametrize(
    "data, match",
    [
        (b"def preprocess(:", "syntax"),
        (b"x = 1", "must define"),
        (b"\xff\xfe\x00", "UTF-8"),
        (b"#" * 300_000, "larger"),
    ],
)
def test_bad_source(data, match):
    with pytest.raises(UploadError, match=match):
        check_source(data)


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)

    def complete(self, system, user):
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a, 10


def fix(code):
    return json.dumps({"explanation": "fitted on train only", "code": code})


def test_patch_is_verified(built):
    r, _ = checks(BATCH, built)
    args = (BATCH, r, built.ds, built.contract, built.classes)
    patch, _, tokens = propose_patch(FakeLLM(fix(LEAK), fix(GOOD)), *args)
    assert patch.code == GOOD and patch.after.clean and tokens == 20
    assert patch.diff == make_diff(BATCH, GOOD) and "-    if True:" in patch.diff
    patch, why, _ = propose_patch(FakeLLM(ConnectionError("down"), "no json"), *args)
    assert patch is None and "no usable answer" in why


def test_job_end_to_end_with_code_patch(tmp_path, monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "process")
    df = table()
    job = make_job(tmp_path, df, BATCH)
    proposal, columns, _ = inspect(job)
    assert {c["column"] for c in columns} == set(df.columns)
    opts, prog = Options(mode="auto", use_llm=True, max_steps=2), Progress()
    llm = FakeLLM(fix(GOOD), *[ConnectionError("down")] * 50)  # rules take over after that
    with pytest.raises(PatchNeedsApproval):
        run_job(job, proposal, opts, prog, embed, llm)
    prog.code["approved"] = True
    r = run_job(job, proposal, opts, prog, embed, llm)
    assert r["code"]["patch_accepted"] and r["code"]["after"]["ok"]
    assert not r["code"]["after"]["findings"]
    with zipfile.ZipFile(job / "bundle.zip") as z:
        want = {"repaired.csv", "changes.csv", "report.md", "trace.jsonl", "contract.json"}
        want |= {"user_pipeline.diff", "user_pipeline.py", "model/model.json"}
        assert want <= set(z.namelist())
        assert "Your training code" in z.read("report.md").decode()
        assert len(pd.read_parquet(io.BytesIO(z.read("repaired.parquet")))) == len(df)


def test_job_survives_a_dead_sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "off")
    job = make_job(tmp_path, table(), GOOD)
    r = run_job(job, inspect(job)[0], Options(mode="auto", max_steps=1), Progress(), embed)
    assert not r["code"]["before"]["ok"] and r["final"]["test_macro_f1"] > 0.6
