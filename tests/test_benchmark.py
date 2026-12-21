"""Week 5: held-out faults and the benchmark runner (no network, scripted LLM)."""

from __future__ import annotations

import json

import pytest
from world import context as _context
from world import embed_fn

from shagent import benchmark, config
from shagent.agent.llm import RateLimited, ScriptedLLM
from shagent.agent.policy import LLMPolicy, RulePolicy
from shagent.agent.training import train_eval
from shagent.diagnostics import run_all
from shagent.faults import inject
from shagent.generic.signals import make_reference
from shagent.repairs import Version

HELDOUT = ["U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8"]


@pytest.mark.parametrize("code", HELDOUT)
def test_heldout_faults_are_reproducible_and_spare_the_test_split(world, code):
    ds, contract, _ = world
    a, truth = inject(code, ds, contract, seed=3)
    b, _ = inject(code, ds, contract, seed=3)
    assert a.items.equals(b.items) and truth.rows and truth.columns
    test = list(ds.ids_in("test"))
    assert a.items.set_index("id").loc[test].equals(ds.items.set_index("id").loc[test])
    assert set(truth.rows) <= set(a.ids_in("train"))  # only train rows are broken
    assert ds.items.equals(world[0].items)  # the input is never modified


def test_heldout_faults_are_not_known_to_the_agent():
    """U1-U8 must not leak into the agent: no module outside the bench imports them."""
    import pathlib

    root = pathlib.Path(benchmark.__file__).parent
    for path in root.rglob("*.py"):
        if "heldout" in path.parts or path.name in ("benchmark.py", "injectors.py"):
            continue
        assert "heldout" not in path.read_text(encoding="utf-8"), path


@pytest.fixture(scope="module")
def reference(world):
    ds, contract, classes = world
    ctx = _context(ds, contract, classes)
    run_all(ctx)
    trained = train_eval(Version(ds, contract), ctx.embeddings, classes)
    return make_reference(
        ds, contract, classes, ctx.embeddings, trained, ctx._cache["label_suggestions"]["id"]
    )


def _escalating_llm(system, user):
    if "Propose 1-3 hypotheses" in system:
        return json.dumps({"hypotheses": []})
    if "decision step of a self-healing" in system:
        return json.dumps(
            {"diagnosis": "unclear", "evidence": [], "action": "STOP", "params": {},
             "confidence": 0.3}
        )  # fmt: skip
    return json.dumps({"verdicts": [], "diagnosis": "unclear", "action": "ESCALATE"})


def _rate_limited(system, user):
    raise RateLimited("daily token cap")


def test_benchmark_runs_resumes_and_reports(world, reference, tmp_path, monkeypatch):
    ds, contract, classes = world
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(benchmark, "RAW_DIR", tmp_path / "results" / "bench" / "raw")

    def make(name, seed):
        if name == "rules":
            return RulePolicy()
        if name == "llm":
            return LLMPolicy(ScriptedLLM(_escalating_llm))
        return LLMPolicy(ScriptedLLM(_rate_limited), use_memory=False)  # llm_nomem

    kw = dict(seeds=[1], only=["U1"], max_steps=2, make=make)
    benchmark.run_benchmark(
        ds, contract, classes, embed_fn, reference, policies=["rules", "llm", "llm_nomem"], **kw
    )
    raw = sorted(p.name for p in benchmark.RAW_DIR.glob("*.json"))
    # clean data needs no LLM call; a rate-limited run records nothing (it would silently
    # be a rules run otherwise) and the policy's remaining runs are skipped
    assert raw == [
        "llm__1__clean.json",
        "llm__1__u1-year-in-two-digits-50.json",
        "llm_nomem__1__clean.json",
        "rules__1__clean.json",
        "rules__1__u1-year-in-two-digits-50.json",
    ], raw
    rows = benchmark.load_raw()
    u1 = next(r for r in rows if r["fault"] == "U1" and r["policy"] == "rules")
    assert u1["group"] == "unseen" and u1["detection"]["noticed"]
    assert u1["detection"]["located"] and u1["detection"]["row_recall"] > 0.8
    clean = next(r for r in rows if r["fault"] is None and r["policy"] == "rules")
    assert not clean["kept"] and clean["test_after"] == clean["test_broken"]

    # resume: nothing is run again
    stamp = {p: p.stat().st_mtime for p in benchmark.RAW_DIR.glob("*.json")}
    benchmark.run_benchmark(ds, contract, classes, embed_fn, reference, policies=["rules"], **kw)
    assert stamp == {p: p.stat().st_mtime for p in benchmark.RAW_DIR.glob("*.json")}

    benchmark.report()
    table = (tmp_path / "results" / "bench_table.md").read_text(encoding="utf-8")
    assert "U1 year in two digits" in table and "Seen vs unseen" in table
    assert (tmp_path / "results" / "bench_recovery.svg").read_text().startswith("<svg")


def test_pooled_recovery_is_not_a_mean_of_ratios():
    def row(scenario, fault, broken, after):
        return {
            "scenario": scenario,
            "fault": fault,
            "group": "seen" if fault else "clean",
            "policy": "rules",
            "seed": 42,
            "test_broken": broken,
            "test_after": after,
        }

    rows = [
        row("clean", None, 0.95, 0.95),
        row("big", "F1", 0.85, 0.90),  # loses 0.10, wins back half
        row("tiny", "F2", 0.945, 0.94),  # loses 0.005, ends 0.005 worse (-100%)
        row("crash", "F7", None, 0.95),  # no broken score: left out
    ]
    x = benchmark.pooled(rows, "seen", "rules")
    assert x["n"] == 2
    assert abs(x["recovery"] - 0.045 / 0.105) < 1e-9
    assert x["low"] <= x["gain"] <= x["high"]
    assert benchmark.pooled(rows, "unseen", "rules") is None
