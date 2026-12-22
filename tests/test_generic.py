"""Week 4: fault-agnostic detection, the sandbox, generated repairs, skills, escalation."""

from __future__ import annotations

import inspect
import json
from dataclasses import replace

import numpy as np
import pytest
from world import context as _context
from world import embed_fn

from shagent.agent.graph import run_agent
from shagent.agent.llm import ScriptedLLM
from shagent.agent.policy import LLMPolicy
from shagent.agent.schemas import Budget
from shagent.agent.skills import SkillLibrary
from shagent.agent.training import train_eval
from shagent.benchmark import run_benchmark
from shagent.diagnostics import run_all
from shagent.faults import inject
from shagent.generic.reference import Reference
from shagent.generic.signals import error_slices, make_reference, profile_shift
from shagent.generic.view import build_view
from shagent.repairs import RepairInput, Version, apply
from shagent.repairs.sandbox import SandboxError, check_code, run_table
from shagent.unknown_bench import HEALTHY_SEEDS


@pytest.fixture(scope="module")
def reference(world):
    ds, contract, classes = world
    ctx = _context(ds, contract, classes)
    run_all(ctx)
    trained = train_eval(Version(ds, contract), ctx.embeddings, classes)
    return make_reference(
        ds, contract, classes, ctx.embeddings, trained, ctx._cache["label_suggestions"]["id"]
    )


def _generic(world, reference, ds):
    _, contract, classes = world
    ctx = _context(ds, contract, classes)
    run_all(ctx)
    view = build_view(ds, contract, set(reference.vocab))
    shift = profile_shift(view, reference, ctx.embeddings)
    t = train_eval(Version(ds, contract), ctx.embeddings, classes)
    sug = ctx._cache["label_suggestions"]["id"]
    slices = error_slices(
        view, reference, ctx.embeddings, classes, t.val_ids, t.val_y, t.val_proba, sug
    )
    return shift, slices


def test_clean_data_matches_its_reference(world, reference):
    shift, slices = _generic(world, reference, world[0])
    assert not shift.fired, shift.summary
    assert not slices.fired, slices.summary


def test_what_a_healthy_retrained_model_also_does_is_not_a_fault(world, reference):
    ds, contract, classes = world
    ctx = _context(ds, contract, classes)
    run_all(ctx)
    view = build_view(ds, contract, set(reference.vocab))
    trained = train_eval(Version(ds, contract), ctx.embeddings, classes)

    def failing_on(k):
        """The healthy model, but it takes a third of class k for class k + 1."""
        proba = trained.val_proba.copy()
        bad = np.flatnonzero(trained.val_y == k)[::3]
        proba[bad] = np.roll(proba[bad], 1, axis=1)
        return replace(trained, val_proba=proba)

    def fires(ref, model):
        return error_slices(
            view, ref, ctx.embeddings, classes, model.val_ids, model.val_y, model.val_proba
        ).fired

    one, other = 0, 2
    ref = make_reference(
        ds, contract, classes, ctx.embeddings, trained, healthy_runs=[failing_on(one)]
    )
    assert fires(reference, failing_on(one))  # a single reference model calls it a fault
    assert not fires(ref, failing_on(one))
    assert fires(ref, failing_on(other))  # anything else is still caught


def test_healthy_seeds_are_not_benchmark_seeds():
    default = inspect.signature(run_benchmark).parameters["seeds"].default
    assert not set(HEALTHY_SEEDS) & set(default)


DEV = [
    ("D1", {"column": "usage", "value": "Sports"}, "profile_shift", "image"),
    ("D2", {}, "profile_shift", "year"),
    ("D3", {"column": "gender", "value": "Women"}, "profile_shift", "text"),
    ("D4", {"column": "usage"}, "profile_shift", "usage"),
    ("D5", {"column": "usage", "value": "Sports"}, "error_slices", "usage"),
]


@pytest.mark.parametrize(("code", "params", "signal", "column"), DEV)
def test_unknown_fault_is_noticed_and_located(world, reference, code, params, signal, column):
    ds, contract, _ = world
    broken, truth = inject(code, ds, contract, seed=1, **params)
    shift, slices = _generic(world, reference, broken)
    f = shift if signal == "profile_shift" else slices
    assert f.fired and column in f.columns, (f.summary, f.columns)
    if signal == "profile_shift" and code != "D3":  # flagged rows are the broken ones
        hit = set(f.rows) & set(truth.rows)
        assert len(hit) >= 0.8 * len(truth.rows)


def test_reference_round_trips(world, reference, tmp_path):
    reference.save(tmp_path)
    again = Reference.load(tmp_path)
    shift_a, _ = _generic(world, reference, world[0])
    shift_b, _ = _generic(world, again, world[0])
    assert again.vocab == reference.vocab and again.bins == reference.bins
    assert shift_a.fired == shift_b.fired is False


# sandbox -------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "code",
    [
        "import os\ndef repair(df):\n    return df",
        "def repair(df):\n    open('x', 'w')\n    return df",
        "def repair(df):\n    return df.__class__",
        "import subprocess\ndef repair(df):\n    return df",
        "def repair(df):\n    df.to_csv('leak.csv')\n    return df",
        "def something_else(df):\n    return df",
        "import numpy as np\ndef repair(df):\n    np.load('x.npy')\n    return df",
        "import pandas as pd\ndef repair(df):\n    pd.io.common.os.remove('x')\n    return df",
        "import pandas as pd\ndef repair(df):\n    return pd.read_json('x')",
        "from pandas.io.common import os\ndef repair(df):\n    return df",
        "from numpy import load\ndef repair(df):\n    return df",
        "from PIL import Image\ndef repair(df):\n    Image.open('x')\n    return df",
        "import re\ndef repair(df):\n    re.enum.sys.exit()\n    return df",
        "def repair(df):\n    df.apply('to_json', args=('leak',))\n    return df",
    ],
)
def test_sandbox_rejects_unsafe_code(code):
    with pytest.raises(SandboxError):
        check_code(code, "table")


def test_sandbox_runs_code_in_a_separate_process_with_a_time_limit():
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3]})
    out = run_table("def repair(df):\n    df['a'] = df['a'] * 10\n    return df", df)
    assert out["a"].tolist() == [10, 20, 30] and df["a"].tolist() == [1, 2, 3]
    with pytest.raises(SandboxError, match="timed out"):
        run_table("def repair(df):\n    while True:\n        pass", df, timeout=3)
    with pytest.raises(SandboxError, match="runtime error"):
        run_table("def repair(df):\n    return df['missing']", df)


RECODE_FIX = (
    "def repair(df):\n"
    "    codes = {'CAS': 'Casual', 'SPO': 'Sports'}\n"
    "    df['usage'] = df['usage'].map(lambda v: codes.get(v, v))\n"
    "    return df\n"
)


def test_generated_repair_fixes_only_flagged_train_rows(world, reference):
    ds, contract, classes = world
    broken, truth = inject("D4", ds, contract, seed=1, column="usage")
    ctx = _context(broken, contract, classes)
    view = build_view(broken, contract, set(reference.vocab))
    findings = {"profile_shift": profile_shift(view, reference, ctx.embeddings)}
    inp = RepairInput(Version(broken, contract), ctx, findings, view=view)
    new, result = apply(
        "GENERATED_REPAIR",
        inp,
        {"code": RECODE_FIX, "description": "decode", "target": "profile_shift"},
    )
    assert result.skipped is None, result.skipped
    assert result.rows_changed == len(truth.rows) and result.skill is not None
    fixed = new.ds.items.set_index("id")["usage"]
    clean = ds.items.set_index("id")["usage"]
    assert (fixed == clean).all()
    after = profile_shift(
        build_view(new.ds, contract, set(reference.vocab)), reference, ctx.embeddings
    )
    assert not after.fired

    # unsafe or useless code is refused before anything changes
    _, r = apply("GENERATED_REPAIR", inp, {"code": "import os\ndef repair(df):\n    return df"})
    assert r.skipped and "sandbox" in r.skipped
    _, r = apply("GENERATED_REPAIR", inp, {"code": "def repair(df):\n    return df"})
    assert r.skipped == "the code changed nothing"
    _, r = apply("GENERATED_REPAIR", inp, {"code": "def repair(df):\n    return df.head(3)"})
    assert r.skipped and "rejected" in r.skipped


# end to end ----------------------------------------------------------------------------
def _scripted_investigator(system, user):
    if "decision step of a self-healing" in system:  # a known tool (drift) fired first
        return json.dumps(
            {
                "diagnosis": "usage shares differ between train and val",
                "evidence": ["drift.columns"],
                "action": "IMPORTANCE_REWEIGHT",
                "params": {},
                "target": "drift",
                "confidence": 0.5,
            }
        )
    if "Propose 1-3 hypotheses" in system:
        return json.dumps(
            {
                "hypotheses": [
                    {
                        "id": "h1",
                        "statement": "usage values were re-encoded as short codes",
                        "test": {
                            "tool": "value_counts",
                            "args": {"column": "usage", "split": "train"},
                        },
                    },
                    {
                        "id": "h2",
                        "statement": "the images changed",
                        "test": {
                            "tool": "compare",
                            "args": {
                                "column": "image_brightness",
                                "a": {"split": "train"},
                                "b": {"split": "val"},
                            },
                        },
                    },
                ]
            }
        )
    return json.dumps(
        {
            "verdicts": [
                {"id": "h1", "supported": True, "why": "CAS/SPO only in train"},
                {"id": "h2", "supported": False, "why": "same brightness"},
            ],
            "diagnosis": "a source system sends 3-letter usage codes",
            "action": "GENERATED_REPAIR",
            "params": {
                "kind": "table",
                "code": RECODE_FIX,
                "description": "decode usage codes",
                "scope": "train",
                "target": "profile_shift",
                "where": {"column": "usage", "op": "in", "value": ["CAS", "SPO"]},
            },
            "confidence": 0.8,
        }
    )


def test_llm_investigates_writes_a_repair_and_rules_reuse_it_as_a_skill(world, reference, tmp_path):
    ds, contract, classes = world
    skills = SkillLibrary(tmp_path / "skills.json")
    broken, _ = inject("D4", ds, contract, seed=1, column="usage")
    llm = ScriptedLLM(_scripted_investigator)
    r = run_agent(
        broken,
        contract,
        classes,
        embed_fn,
        policy=LLMPolicy(llm),
        budget=Budget(max_steps=3),
        run_dir=tmp_path / "llm",
        echo=False,
        reference=reference,
        skills=skills,
    )
    # drift (a known tool) fires too and is mitigated first; reweighting cannot explain
    # *new* category values, so the leftover signal is investigated and repaired
    assert r["kept_actions"][-1] == "GENERATED_REPAIR", r["history"]
    assert r["stop_reason"] == "HEALTHY" and len(llm.calls) == 3
    events = [json.loads(x) for x in open(tmp_path / "llm" / "trace.jsonl")]
    assert any(e["node"] == "investigate" for e in events)
    assert len(skills.skills) == 1 and skills.skills[0].signature

    # the same kind of fault again (another seed): the rule policy, with no LLM at all,
    # retrieves the skill by its signal signature and applies it
    again, _ = inject("D4", ds, contract, seed=2, column="usage")
    r = run_agent(
        again,
        contract,
        classes,
        embed_fn,
        budget=Budget(max_steps=3),
        run_dir=tmp_path / "rules",
        echo=False,
        reference=reference,
        skills=SkillLibrary(tmp_path / "skills.json"),
    )
    assert r["kept_actions"][-1] == "GENERATED_REPAIR" and r["stop_reason"] == "HEALTHY"
    assert SkillLibrary(tmp_path / "skills.json").skills[0].uses == 1


def test_rules_escalate_an_unknown_fault_with_an_incident_report(world, reference, tmp_path):
    ds, contract, classes = world
    broken, _ = inject("D2", ds, contract, seed=1)
    r = run_agent(
        broken,
        contract,
        classes,
        embed_fn,
        budget=Budget(max_steps=3),
        run_dir=tmp_path,
        echo=False,
        reference=reference,
        skills=SkillLibrary(None),
    )
    assert r["stop_reason"] == "ESCALATED" and r["incident"]
    text = (tmp_path / "incident.md").read_text(encoding="utf-8")
    assert "year" in text and "What changed" in text
    assert r["final"]["test_macro_f1"] == r["initial"]["test_macro_f1"]  # nothing applied


def test_known_fault_side_effects_do_not_escalate(world, reference, tmp_path):
    ds, contract, classes = world
    broken, _ = inject("F8", ds, contract, seed=1, kind="tabular", column="usage")
    r = run_agent(
        broken,
        contract,
        classes,
        embed_fn,
        budget=Budget(max_steps=4),
        run_dir=tmp_path,
        echo=False,
        reference=reference,
    )
    assert "DROP_FEATURE" in r["kept_actions"]
    assert r["stop_reason"] in ("HEALTHY", "NOTHING_LEFT") and not r.get("incident")
    assert np.isfinite(r["final"]["test_macro_f1"])
