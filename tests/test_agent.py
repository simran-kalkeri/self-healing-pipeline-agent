"""Agent core: scoring formula, repair safety, LLM handling, and end-to-end runs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from world import context as _context
from world import embed_fn

from shagent.agent.graph import run_agent
from shagent.agent.llm import ScriptedLLM
from shagent.agent.memory import FAIL_PENALTY, RESOLVE_CREDIT, STRUCTURAL_CREDIT, Memory, judge
from shagent.agent.policy import LLMPolicy
from shagent.agent.schemas import Budget
from shagent.diagnostics import run_all
from shagent.faults import inject
from shagent.repairs import MAX_DROP_FRACTION, RepairInput, Version, apply


# scoring ------------------------------------------------------------------------------
def test_scoring_formula():
    m = Memory()
    v = judge("RELABEL_OR_DROP_NOISY", 0.80, 0.85, True, False)
    assert v.success and v.resolved
    assert m.update("RELABEL_OR_DROP_NOISY", "label_issues", v) == pytest.approx(
        0.05 + RESOLVE_CREDIT
    )
    v = judge("REPAIR_SCHEMA", None, 0.9, True, False)  # crash -> trains
    assert v.success and v.structural
    assert m.update("REPAIR_SCHEMA", "schema_check", v) == pytest.approx(
        RESOLVE_CREDIT + STRUCTURAL_CREDIT
    )
    v = judge("SWITCH_MODEL", 0.90, 0.88, False, False)
    assert not v.success
    assert m.update("SWITCH_MODEL", None, v) == pytest.approx(-(FAIL_PENALTY + 0.02))
    m.update("SWITCH_MODEL", None, v)
    assert m.ineffective == ["SWITCH_MODEL"]
    # removing leaked twins lowers the inflated val F1: judged by the finding alone
    assert judge("DEDUPLICATE", 0.95, 0.93, True, False).success
    assert not judge("DEDUPLICATE", 0.95, 0.96, True, True).success
    # a mitigation keeps firing (the data is still imbalanced) but counts as handled
    v = judge("CLASS_WEIGHTS", 0.90, 0.905, True, True)
    m.update("CLASS_WEIGHTS", "class_balance", v)
    assert v.success and "class_balance" in m.handled


# repair safety ------------------------------------------------------------------------
REPAIRS = [
    ("F1", {"rate": 0.3}, "RELABEL_OR_DROP_NOISY", {"mode": "hybrid"}),
    ("F2", {"rate": 0.25, "kinds": ("blur", "noise", "blank")}, "DROP_CORRUPT_IMAGES", {}),
    ("F5", {"rate": 0.2}, "DEDUPLICATE", {}),
    ("F8", {"kind": "tabular", "column": "usage"}, "DROP_FEATURE", {"mode": "values"}),
    ("F8", {"kind": "image", "n_classes": 2}, "DROP_FEATURE", {"column": "image"}),
    (
        "F6",
        {"kind": "subpopulation", "column": "gender", "value": "Women"},
        "IMPORTANCE_REWEIGHT",
        {},
    ),
]


@pytest.mark.parametrize(("code", "fparams", "action", "params"), REPAIRS)
def test_repair_fixes_train_only_and_respects_drop_cap(world, code, fparams, action, params):
    ds, contract, classes = world
    broken, truth = inject(code, ds, contract, seed=1, **fparams)
    ctx = _context(broken, contract, classes)
    findings = {f.diagnostic: f for f in run_all(ctx)}
    v = Version(broken, contract)
    new, result = apply(action, RepairInput(v, ctx, findings), params)
    assert result.skipped is None, result.skipped
    assert new.id != v.id and new.parent == v.id

    test_ids = set(broken.ids_in("test"))
    assert test_ids == set(new.ds.ids_in("test"))
    cols = broken.items.columns
    before = broken.items[broken.items["id"].isin(test_ids)].set_index("id").sort_index()
    after = new.ds.items[new.ds.items["id"].isin(test_ids)].set_index("id").sort_index()
    pd.testing.assert_frame_equal(after[cols.drop("id")], before[cols.drop("id")])
    assert set(new.ds.ids_in("val")) == set(broken.ids_in("val"))
    if new.sample_weights is not None:
        assert set(new.sample_weights.index) <= set(broken.ids_in("train"))
    assert new.rows_dropped() <= MAX_DROP_FRACTION * v.n_train_original
    # the parent is untouched, so a rollback is exact
    pd.testing.assert_frame_equal(v.ds.items, broken.items)


def test_reweighting_upweights_the_dropped_subgroup(world):
    ds, contract, classes = world
    broken, _ = inject(
        "F6", ds, contract, seed=1, kind="subpopulation", column="gender", value="Women"
    )
    ctx = _context(broken, contract, classes)
    findings = {f.diagnostic: f for f in run_all(ctx)}
    new, _ = apply("IMPORTANCE_REWEIGHT", RepairInput(Version(broken, contract), ctx, findings))
    gender = broken.items.set_index("id")["gender"]
    w = new.sample_weights
    assert w[gender[w.index] == "Women"].mean() > 2 * w[gender[w.index] == "Men"].mean()


def _repair_once(world, code, fparams, action, params=None):
    ds, contract, classes = world
    broken, truth = inject(code, ds, contract, seed=1, **fparams)
    ctx = _context(broken, contract, classes)
    findings = {f.diagnostic: f for f in run_all(ctx)}
    new, result = apply(action, RepairInput(Version(broken, contract), ctx, findings), params)
    after = {f.diagnostic: f for f in run_all(_context(new.ds, new.contract, classes))}
    return broken, truth, new, result, after


def test_schema_cast_also_fills_the_unparseable_values(world):
    ds, contract, classes = world
    strict = contract.model_copy(deep=True)
    strict.max_null_fraction = {**strict.max_null_fraction, "default": 0.01}
    _, _, new, result, after = _repair_once(
        (ds, strict, classes), "F7", {"kind": "type", "column": "year"}, "REPAIR_SCHEMA"
    )
    assert any("train median" in c for c in result.changes), result.changes
    assert pd.api.types.is_numeric_dtype(new.ds.items["year"])
    assert new.ds.items["year"].notna().all()
    assert not after["schema_check"].fired, after["schema_check"].summary


def test_watermark_is_painted_out_not_deleted(world):
    broken, truth, new, result, after = _repair_once(
        world, "F8", {"kind": "image", "n_classes": 2}, "DROP_FEATURE", {"column": "image"}
    )
    assert "painted out" in result.changes[0]
    assert not after["shortcut"].fired, after["shortcut"].summary
    assert new.ds.items["image_path"].notna().all()  # every row keeps a photo


# end to end ---------------------------------------------------------------------------
def _run(ds, contract, classes, tmp_path, **kw):
    return run_agent(ds, contract, classes, embed_fn, run_dir=tmp_path, echo=False, **kw)


def test_clean_data_needs_no_repair(world, tmp_path):
    ds, contract, classes = world
    r = _run(ds, contract, classes, tmp_path)
    assert r["stop_reason"] == "HEALTHY" and r["steps"] == 0 and r["changelog"] == []
    assert r["final"]["test_macro_f1"] == r["initial"]["test_macro_f1"]


def test_agent_unbreaks_a_renamed_column(world, tmp_path):
    ds, contract, classes = world
    broken, _ = inject("F7", ds, contract, kind="rename", column="baseColour")
    r = _run(broken, contract, classes, tmp_path)
    assert r["initial"]["crashed"] and r["initial"]["test_macro_f1"] is None
    assert r["kept_actions"][0] == "REPAIR_SCHEMA"
    assert r["final"]["test_macro_f1"] > 0.8
    assert r["stop_reason"] in ("HEALTHY", "NOTHING_LEFT")

    nodes = [json.loads(line)["node"] for line in open(tmp_path / "trace.jsonl")]
    assert nodes[:4] == ["contract_check", "train_eval", "record", "validate"]
    assert {"diagnose", "decide", "repair", "final_report"} <= set(nodes)
    assert (tmp_path / "report.md").read_text(encoding="utf-8").count("REPAIR_SCHEMA") >= 1


def test_agent_fixes_leakage_and_label_noise_without_making_test_worse(world, tmp_path):
    ds, contract, classes = world
    leaked, _ = inject("F5", ds, contract, seed=1, rate=0.2)
    r = _run(leaked, contract, classes, tmp_path / "leak")
    assert r["kept_actions"][:1] == ["DEDUPLICATE"]

    noisy, _ = inject("F1", ds, contract, seed=1, rate=0.3)
    r = _run(noisy, contract, classes, tmp_path / "noise")
    first = next(h for h in r["history"] if h["action"])
    assert first["action"] == "RELABEL_OR_DROP_NOISY"
    assert r["final"]["test_macro_f1"] >= r["initial"]["test_macro_f1"] - 0.01


# LLM policy ---------------------------------------------------------------------------
def _answer(action, target=None, **params):
    return json.dumps(
        {
            "diagnosis": "x",
            "evidence": [f"{target}.fired"],
            "action": action,
            "params": params,
            "target": target,
            "confidence": 0.7,
        }
    )


def test_llm_policy_retries_invalid_answers_and_rolls_back_bad_repairs(world, tmp_path):
    ds, contract, classes = world
    llm = ScriptedLLM(["not json at all", _answer("SWITCH_MODEL"), _answer("STOP")])
    r = _run(ds, contract, classes, tmp_path, policy=LLMPolicy(llm), budget=Budget(max_steps=3))
    # clean data is healthy before the LLM is ever asked
    assert r["stop_reason"] == "HEALTHY" and llm.calls == []

    leaked, _ = inject("F5", ds, contract, seed=1, rate=0.2)
    llm = ScriptedLLM(
        [
            "not json at all",
            _answer("SWITCH_MODEL"),
            _answer("DEDUPLICATE", "leakage"),
            _answer("STOP"),
        ]
    )
    r = _run(
        leaked, contract, classes, tmp_path / "b", policy=LLMPolicy(llm), budget=Budget(max_steps=4)
    )
    steps = [h for h in r["history"] if h["action"]]
    assert steps[0]["action"] == "SWITCH_MODEL"  # after one invalid answer and a retry
    if not steps[0]["success"]:
        assert steps[0]["rolled_back"] and r["config"]["model"] == "mlp"
    assert "DEDUPLICATE" in r["kept_actions"]
    assert r["budget"]["llm_calls"] >= 3 and r["budget"]["tokens"] > 0


def test_guardrail_and_outage_fallback(world, tmp_path):
    ds, contract, classes = world
    broken, _ = inject("F7", ds, contract, kind="rename", column="baseColour")
    # the LLM ignores the broken contract: the guardrail forces REPAIR_SCHEMA
    llm = ScriptedLLM([_answer("CLASS_WEIGHTS", "class_balance"), _answer("STOP")])
    r = _run(broken, contract, classes, tmp_path, policy=LLMPolicy(llm), budget=Budget(max_steps=2))
    assert r["kept_actions"][:1] == ["REPAIR_SCHEMA"]

    class Down:
        model = "down"

        def complete(self, system, user):
            raise TimeoutError

    r = _run(
        broken,
        contract,
        classes,
        tmp_path / "down",
        policy=LLMPolicy(Down()),
        budget=Budget(max_steps=2),
    )
    assert r["kept_actions"][:1] == ["REPAIR_SCHEMA"]  # rules took over
    events = [json.loads(x) for x in open(tmp_path / "down" / "trace.jsonl")]
    sources = [e["decision"]["source"] for e in events if e["node"] == "decide"]
    assert sources and set(sources) == {"fallback"}


def test_budget_stops_the_loop(world, tmp_path):
    ds, contract, classes = world
    noisy, _ = inject("F1", ds, contract, seed=1, rate=0.3)
    r = _run(noisy, contract, classes, tmp_path, budget=Budget(max_steps=1))
    assert r["steps"] == 1 and r["stop_reason"] == "MAX_STEPS"
    assert np.isfinite(r["final"]["test_macro_f1"])
