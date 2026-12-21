"""Approval mode, resuming, stale weights and the sandbox modes."""

import numpy as np
import pandas as pd
import pytest

from shagent.agent.graph import Agent
from shagent.agent.journal import ApprovalNeeded, Journal
from shagent.agent.schemas import Budget
from shagent.agent.training import Trained
from shagent.diagnostics import Finding
from shagent.faults import inject
from shagent.repairs import Version, isolation
from tests.world import embed_fn, world  # noqa: F401


def make(classes, journal=None):
    return Agent(classes, embed_fn, budget=Budget(max_steps=3), journal=journal)


def drive(faulty, contract, classes, approve):
    """Run in approve mode; a fresh Agent resumes after every answer."""
    entries, asked = [], []
    for _ in range(10):
        agent = make(classes, Journal("approve", entries))
        try:
            return agent.run(faulty, contract), asked, agent
        except ApprovalNeeded as exc:
            asked.append(exc.decision.action)
            Journal("approve", entries).answer(approve)
    raise AssertionError("never finished")


@pytest.fixture(scope="module")
def faulty(world):  # noqa: F811
    ds, contract, _ = world
    return inject("F7", ds, contract, kind="rename", column="baseColour")[0]


def key(r):
    return [(h["action"], h["success"], h["val_macro_f1"]) for h in r["history"]]


def test_approving_everything_equals_auto(world, faulty):  # noqa: F811
    _, contract, classes = world
    auto = make(classes).run(faulty, contract)
    result, asked, _ = drive(faulty, contract, classes, True)
    assert asked and auto["kept_actions"] and key(result) == key(auto)
    assert result["final"]["test_macro_f1"] == auto["final"]["test_macro_f1"]


def test_rejecting_everything_changes_nothing(world, faulty):  # noqa: F811
    _, contract, classes = world
    result, asked, agent = drive(faulty, contract, classes, False)
    assert asked and not result["changelog"] and not result["kept_actions"]
    pd.testing.assert_frame_equal(agent.final[0].ds.items, faulty.items)


def test_report_mode_never_changes_data(world, faulty):  # noqa: F811
    _, contract, classes = world
    agent = make(classes, Journal("report"))
    result = agent.run(faulty, contract)
    assert result["stop_reason"] == "REPORT_ONLY" and not result["changelog"]
    assert agent.journal.entries[0]["decision"]["action"] != "STOP"


@pytest.mark.parametrize("new_f1, dropped", [(0.90, True), (0.80, False)])
def test_stale_weights(world, monkeypatch, new_f1, dropped):  # noqa: F811
    ds, contract, classes = world
    agent = make(classes)
    v = Version(ds, contract).child(sample_weights=pd.Series(np.ones(3)))
    old = Trained("a", val={"macro_f1": 0.90})
    new = Trained("b", val={"macro_f1": new_f1})
    monkeypatch.setattr(agent, "train_eval", lambda s: {"trained": new})
    drift = Finding(diagnostic="drift", fired=False, fault_hint="F5", score=0, summary="ok")
    s = {"version": v, "findings": {"drift": drift}, "trained": old, "step": 2}
    out = agent._drop_stale_weights(s)
    assert bool(out) is dropped
    if dropped:
        assert out["version"].sample_weights is None and out["version"].changelog
    still = drift.model_copy(update={"fired": True})
    assert not agent._drop_stale_weights(s | {"findings": {"drift": still}})


# isolation ---------------------------------------------------------------------------
def test_isolation_returns_only_new_flat_files(monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "process")
    code = b"import os\nprint('noise')\nos.mkdir('d')\nopen('out.txt','w').write(open('in').read())"
    assert isolation.run({"a.py": code, "in": b"hi"}, ["a.py"], 30) == {"out.txt": b"hi"}


def test_isolation_timeout_and_crash(monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "process")
    with pytest.raises(isolation.IsolationError, match="timed out"):
        isolation.run({"a.py": b"while True: pass"}, ["a.py"], 1)
    with pytest.raises(isolation.IsolationError, match="ZeroDivisionError"):
        isolation.run({"a.py": b"1/0"}, ["a.py"], 30)


def test_isolation_off_refuses(monkeypatch):
    monkeypatch.setenv("SHAGENT_SANDBOX", "off")
    with pytest.raises(isolation.IsolationError, match="not run"):
        isolation.run({"a.py": b""}, ["a.py"], 5)


def test_docker_command_is_locked_down():
    args = isolation.docker_command("n", ["a.py"], 5)
    cmd = " ".join(args)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges"):
        assert flag in cmd
    for flag in ("--pids-limit", "--memory", "--user 65534"):
        assert flag in cmd
    assert "-v" not in args and "--mount" not in args and "--volume" not in args
