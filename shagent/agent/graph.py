"""The agent loop as a LangGraph state machine (BUILD_PLAN section 5).

    contract_check ─┬─> diagnose ─> train_eval ─> record ─> validate ─┬─> decide ─> repair ─┐
                    └──────────────────^ (contract broken:             └─> final_report      │
                                         skip the other tools)                              │
          ^─────────────────────────────────────────────────────────────────────────────────┘

``record`` judges the previous repair against the version it was applied to and
rolls it back when it made things worse. ``final_report`` scores the initial and the
final version on the locked test split, once.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from shagent.agent.incident import incident_markdown
from shagent.agent.journal import Journal
from shagent.agent.memory import TOLERANCE, Memory, Verdict, judge
from shagent.agent.policy import (
    UNKNOWN,
    Observation,
    RulePolicy,
    action_key,
    explained,
    known_columns,
    open_targets,
    remaining,
)
from shagent.agent.schemas import (
    Budget,
    Decision,
    DiagnosticReport,
    EvalSummary,
    FindingSummary,
    StepRecord,
)
from shagent.agent.skills import Skill, SkillLibrary, signature
from shagent.agent.trace import Tracer
from shagent.agent.training import Trained, train_eval
from shagent.data.contract import Contract
from shagent.diagnostics import Context, Finding, run_all
from shagent.diagnostics.checks import schema_check
from shagent.faults.base import Dataset
from shagent.generic.reference import Reference
from shagent.generic.signals import error_slices, profile_shift
from shagent.generic.view import build_view
from shagent.repairs import ACTIONS, RepairInput, Version, apply
from shagent.repairs.base import RepairResult

STAGNATION_WINDOW = 3


class State(TypedDict, total=False):
    step: int
    version: Version
    emb: dict | None
    ctx: Context | None
    view: Any | None  # fault-agnostic per-row view (only with a reference)
    findings: dict[str, Finding]
    trained: Trained
    initial: Trained
    initial_findings: dict  # what the first diagnosis found (for detection scoring)
    report: DiagnosticReport
    prev: dict | None  # bundle of the version before the last repair (for rollback)
    pending: dict | None  # the last repair, judged by the next ``record``
    decision: Decision | None
    history: list[StepRecord]
    contract_broken: bool
    stop_reason: str | None
    result: dict


@dataclass
class Agent:
    classes: list[str]
    embed: Callable[[Dataset], dict]
    policy: Any = field(default_factory=RulePolicy)
    budget: Budget = field(default_factory=Budget)
    seed: int = 42
    tracer: Tracer = field(default_factory=lambda: Tracer(None, echo=False))
    memory: Memory = field(default_factory=Memory)
    reference: Reference | None = None  # healthy profile -> fault-agnostic signals
    skills: SkillLibrary | None = None
    journal: Journal | None = None  # approval mode and resuming a stopped run
    share_rows: bool = True  # may example rows be shown to the LLM?
    final: tuple | None = None  # (Version, Trained) once the run has finished

    # nodes ---------------------------------------------------------------------------
    def contract_check(self, s: State) -> State:
        v = s["version"]
        f = schema_check(Context(v.ds, v.contract, self.classes))
        self.tracer.log(
            "contract_check",
            s["step"],
            f.summary if f.fired else "ok",
            violations=f.evidence.get("violations", []),
        )
        return {
            "findings": {"schema_check": f},
            "contract_broken": f.fired,
            "ctx": None,
            "emb": None,
            "view": None,
        }

    def diagnose(self, s: State) -> State:
        v = s["version"]
        emb = self.embed(v.ds)
        ctx = Context(v.ds, v.contract, self.classes, emb, seed=self.seed)
        findings = {f.diagnostic: f for f in run_all(ctx)}
        view = None
        if self.reference is not None:
            view = build_view(v.ds, v.contract, set(self.reference.vocab))
            findings["profile_shift"] = profile_shift(view, self.reference, emb, self.seed)
        fired = [n for n, f in findings.items() if f.fired]
        self.tracer.log(
            "diagnose",
            s["step"],
            f"fired={fired}",
            findings={n: f.summary for n, f in findings.items()},
        )
        return {"findings": findings, "ctx": ctx, "emb": emb, "view": view}

    def train_eval(self, s: State) -> State:
        v = s["version"]
        emb = s.get("emb") or self.embed(v.ds)
        trained = train_eval(v, emb, self.classes, self.seed)
        msg = f"crashed: {trained.crashed}" if trained.crashed else f"val F1 {trained.val_f1:.4f}"
        self.tracer.log(
            "train_eval", s["step"], msg, config=v.config.model_dump(), slices=trained.slices
        )
        out: State = {"trained": trained, "emb": emb}
        if "initial" not in s:
            out["initial"] = trained
        findings = s["findings"]
        view = s.get("view")
        if self.reference is not None and view is not None and not trained.crashed:
            sug = s["ctx"]._cache.get("label_suggestions") if s.get("ctx") else None
            f = error_slices(
                view,
                self.reference,
                emb,
                self.classes,
                trained.val_ids,
                trained.val_y,
                trained.val_proba,
                None if sug is None else sug["id"],
            )
            findings = {**findings, "error_slices": f}
            self.tracer.log(
                "error_slices", s["step"], f.summary if f.fired else "", evidence=f.evidence
            )
            out["findings"] = findings
        if "initial" not in s:
            out["initial_findings"] = {
                n: {"fired": f.fired, "columns": list(f.columns), "rows": list(f.rows)}
                for n, f in findings.items()
            }
        out["report"] = self._report(s["step"], v, findings, trained)
        return out

    def record(self, s: State) -> State:
        pending, step = s.get("pending"), s["step"]
        trained, findings = s["trained"], s["findings"]
        history = list(s.get("history", []))
        if pending is None:
            history.append(
                StepRecord(
                    step=step,
                    version=s["version"].id,
                    val_macro_f1=trained.val_f1,
                    fired=[n for n, f in findings.items() if f.fired],
                )
            )
            self.tracer.log("record", step, "baseline recorded")
            return {"history": history}
        prev = s["prev"]
        target = pending["target"]
        before = prev["findings"].get(target) if target else None
        after = findings.get(target) if target else None
        verdict = judge(
            pending["action"],
            prev["trained"].val_f1,
            trained.val_f1,
            bool(before and before.fired),
            bool(after is None or after.fired),
        )
        delta = self.memory.update(pending["action"], target, verdict, pending["key"])
        fixed = (
            verdict.success and verdict.resolved and ACTIONS[pending["action"]].kind == "resolve"
        )
        if fixed and before is not None and target not in UNKNOWN:
            self.memory.explained |= known_columns(target, before)  # the fix changed these
        if verdict.success and pending.get("skill") and self.skills is not None:
            fields = {
                k: v for k, v in pending["skill"].items() if k in Skill.model_fields and k != "id"
            }
            sk = self.skills.add(
                Skill(
                    **fields,
                    signature=pending["signature"],
                    result={"val_f1_change": verdict.improvement, "resolved": verdict.resolved},
                )
            )
            self.tracer.log("record", step, f"saved skill {sk.id}: {sk.description}")
        if verdict.success and pending.get("skill_id") and self.skills is not None:
            self.skills.used(pending["skill_id"])
        rec = StepRecord(
            step=step,
            version=s["version"].id,
            action=pending["action"],
            target=target,
            val_macro_f1=trained.val_f1,
            improvement=verdict.improvement,
            resolved=verdict.resolved,
            success=verdict.success,
            rolled_back=not verdict.success,
            changes=pending["changes"],
            fired=[n for n, f in findings.items() if f.fired],
        )
        history.append(rec)
        imp = "n/a" if verdict.improvement is None else f"{verdict.improvement:+.4f}"
        self.tracer.log(
            "record",
            step,
            f"{pending['action']}: {verdict.reason} (dval {imp}, score {delta:+.3f})"
            + ("" if verdict.success else " -> rolled back"),
            record=rec,
            memory=self.memory.snapshot(),
        )
        out: State = {"history": history, "pending": None}
        if not verdict.success:  # restore the version the repair was applied to
            out |= {k: prev[k] for k in ("version", "trained", "findings", "ctx", "emb", "view")}
            out["report"] = self._report(step, prev["version"], prev["findings"], prev["trained"])
        elif fixed:
            out |= self._drop_stale_weights(s)
        return out

    def _drop_stale_weights(self, s: State) -> State:
        """Row weights computed from broken data must not outlive the breakage.

        IMPORTANCE_REWEIGHT may be kept first and the root cause repaired later. Once the
        drift it answered no longer fires, train without the weights and keep that
        version unless val F1 drops by more than noise."""
        v, drift = s["version"], s["findings"].get("drift")
        if v.sample_weights is None or drift is None or drift.fired:
            return {}
        plain = v.child(sample_weights=None)
        plain.changelog.append("removed the importance weights: the drift they answered is gone")
        cand = self.train_eval({**s, "version": plain})
        old, new = s["trained"].val_f1, cand["trained"].val_f1
        keep = new is not None and old is not None and new >= old - TOLERANCE
        self.tracer.log(
            "record",
            s["step"],
            f"drift is gone: val F1 {_f(old)} with its weights, {_f(new)} without -> "
            + ("weights removed" if keep else "weights kept"),
            version=plain.id if keep else v.id,
        )
        if not keep:
            return {}
        self.memory.handled.discard("drift")
        return {"version": plain, **cand}

    def validate(self, s: State) -> State:
        step = s["step"]
        reason = self.budget.exceeded(step)
        hist = [h for h in s.get("history", []) if h.action]
        if (
            not reason
            and len(hist) >= STAGNATION_WINDOW
            and not any(h.success for h in hist[-STAGNATION_WINDOW:])
        ):
            reason = "STAGNATION"
        if not reason:
            obs = self._obs(s)
            crashed = bool(s["trained"].crashed)
            targets = open_targets(obs)
            if not targets and not crashed:
                reason = "HEALTHY"
            elif not crashed and not any(remaining(t, obs) for t in targets):
                reason = "NOTHING_LEFT"  # open findings, but every known repair was tried
                if self.policy.name not in ("rules",):
                    reason = None  # an LLM / random policy may still try other actions
        self.tracer.log("validate", step, f"stop: {reason}" if reason else "", stop=reason)
        return {"stop_reason": reason}

    def decide(self, s: State) -> State:
        obs = self._obs(s)
        # ApprovalNeeded leaves the loop here; a later run replays the journal up to it
        d = self.journal.next(self.policy, obs) if self.journal else self.policy.decide(obs)
        self.tracer.log(
            "decide",
            s["step"],
            f"{d.action} {d.params or ''} [{d.source}] - {d.diagnosis}",
            decision=d,
            budget=self.budget.left(s["step"]),
        )
        out: State = {"decision": d}
        if self.journal and self.journal.report_only:
            out["stop_reason"] = "REPORT_ONLY"
        elif d.action == "STOP":
            out["stop_reason"] = "POLICY_STOP" + (f" ({d.note})" if d.note else "")
        elif d.action == "ESCALATE":
            out["stop_reason"] = "ESCALATED"
            self.memory.update(
                "ESCALATE",
                d.target,
                Verdict(True, None, False, False, ""),
                action_key(d.action, d.params),
            )
        return out

    def repair(self, s: State) -> State:
        d, v, step = s["decision"], s["version"], s["step"]
        inp = RepairInput(
            v,
            s.get("ctx") or Context(v.ds, v.contract, self.classes),
            s["findings"],
            train_fn=self._val_f1,
            view=s.get("view"),
            skills=self.skills,
        )
        try:
            if d.rejected:
                new, result = v, RepairResult(action=d.action, skipped="rejected by the user")
            else:
                new, result = apply(d.action, inp, d.params)
        except Exception as exc:
            new, result = v, None
            skipped = f"repair raised {type(exc).__name__}: {exc}"
        else:
            skipped = result.skipped
        key = action_key(d.action, d.params)
        if skipped:
            verdict = Verdict(False, None, False, False, f"skipped: {skipped}")
            self.memory.update(d.action, d.target, verdict, key)
            history = [
                *s.get("history", []),
                StepRecord(
                    step=step,
                    version=v.id,
                    action=d.action,
                    target=d.target,
                    success=False,
                    changes=[f"skipped: {skipped}"],
                ),
            ]
            self.tracer.log("repair", step, f"{d.action} skipped: {skipped}")
            return {"history": history, "pending": None, "step": step + 1}
        new.changelog = [*v.changelog, *result.changes]
        self.tracer.log(
            "repair", step, "; ".join(result.changes), result=result, version=new.id, parent=v.id
        )
        prev = {k: s.get(k) for k in ("version", "trained", "findings", "ctx", "emb", "view")}
        target_finding = s["findings"].get(d.target) if d.target else None
        return {
            "version": new,
            "prev": prev,
            "step": step + 1,
            "pending": {
                "action": d.action,
                "target": d.target,
                "key": key,
                "changes": result.changes,
                "skill": result.skill,
                "skill_id": d.params.get("skill_id"),
                "signature": signature(target_finding) if target_finding else [],
            },
        }

    def final_report(self, s: State) -> State:
        initial, final = s["initial"], s["trained"]
        v = s["version"]
        self.final = (v, final)
        test0 = initial.test_metrics(self.classes)
        test1 = final.test_metrics(self.classes)
        kept = [h for h in s.get("history", []) if h.action and h.success]
        result = {
            "stop_reason": s.get("stop_reason"),
            "steps": s["step"],
            "policy": self.policy.name,
            "initial": {
                "val_macro_f1": initial.val_f1,
                "crashed": initial.crashed,
                "test_macro_f1": test0["macro_f1"] if test0 else None,
            },
            "final": {
                "version": v.id,
                "val_macro_f1": final.val_f1,
                "crashed": final.crashed,
                "test_macro_f1": test1["macro_f1"] if test1 else None,
                "test_accuracy": test1["accuracy"] if test1 else None,
            },
            "kept_actions": [h.action for h in kept],
            "initial_findings": s.get("initial_findings", {}),
            "changelog": v.changelog,
            "config": v.config.model_dump(),
            "train_rows_dropped": v.rows_dropped(),
            "memory": self.memory.snapshot(),
            "budget": {
                "llm_calls": self.budget.llm_calls,
                "tokens": self.budget.tokens,
                "seconds": round(time.time() - self.budget.started, 1),
            },
            "history": [h.model_dump() for h in s.get("history", [])],
        }
        report = s.get("report")
        open_left = report is not None and any(f.fired and not f.handled for f in report.findings)
        if result["stop_reason"] == "ESCALATED" or (
            open_left and result["stop_reason"] != "HEALTHY"
        ):
            result["incident"] = True
            self.tracer.write(
                "incident.md",
                incident_markdown(result, report, getattr(self.policy, "investigations", [])),
            )
        self.tracer.log(
            "final_report",
            s["step"],
            f"test F1 {_f(result['initial']['test_macro_f1'])} -> "
            f"{_f(result['final']['test_macro_f1'])} ({result['stop_reason']})",
            result=result,
        )
        return {"result": result}

    # helpers -------------------------------------------------------------------------
    def _val_f1(self, v: Version) -> float:
        return train_eval(v, self.embed(v.ds), self.classes, self.seed).val_f1 or 0.0

    def _obs(self, s: State) -> Observation:
        tools, v, trained = None, s["version"], s.get("trained")
        if s.get("view") is not None and trained is not None and not trained.crashed:
            from shagent.agent.investigate import Tools

            wrong = trained.val_proba.argmax(1) != trained.val_y
            tools = Tools(
                s["view"],
                v.ds.items,
                v.ds.id_column,
                v.contract.modalities["text"].column,
                trained.val_ids,
                wrong,
                reference=self.reference,
                share_rows=self.share_rows,
            )
        return Observation(
            s["report"],
            s.get("history", []),
            self.memory,
            self.budget,
            s["step"],
            findings=s.get("findings"),
            skills=self.skills,
            tools=tools,
            raw_columns=list(v.ds.items.columns),
            trace=self.tracer.log,
        )

    def _handled(self, name: str, f: Finding, findings: dict) -> bool:
        if name in self.memory.handled:
            return True
        return explained(name, f, findings, self.memory)

    def _report(self, step, v: Version, findings, trained: Trained) -> DiagnosticReport:
        ev = None
        if trained is not None:
            per_class = trained.val.get("per_class_f1", {})
            ev = EvalSummary(
                crashed=trained.crashed,
                val_macro_f1=None if trained.val_f1 is None else round(trained.val_f1, 4),
                worst_classes={
                    k: round(x, 3) for k, x in sorted(per_class.items(), key=lambda kv: kv[1])[:5]
                },
                worst_slices=trained.slices,
            )
        return DiagnosticReport(
            step=step,
            version=v.id,
            contract_ok=not findings.get(
                "schema_check",
                Finding(
                    diagnostic="schema_check", fired=False, fault_hint="F7", score=0, summary="ok"
                ),
            ).fired,
            findings=[
                FindingSummary.of(f, handled=self._handled(n, f, findings))
                for n, f in findings.items()
            ],
            eval=ev,
            train_rows=len(v.ds.ids_in("train")),
            train_rows_dropped=v.rows_dropped(),
            drop_budget_left=v.drop_budget(),
        )

    # graph ---------------------------------------------------------------------------
    def graph(self):
        g = StateGraph(State)
        for name in (
            "contract_check",
            "diagnose",
            "train_eval",
            "record",
            "validate",
            "decide",
            "repair",
            "final_report",
        ):
            g.add_node(name, getattr(self, name))
        g.set_entry_point("contract_check")
        g.add_conditional_edges(
            "contract_check", lambda s: "train_eval" if s["contract_broken"] else "diagnose"
        )
        g.add_edge("diagnose", "train_eval")
        g.add_edge("train_eval", "record")
        g.add_edge("record", "validate")
        g.add_conditional_edges(
            "validate", lambda s: "final_report" if s.get("stop_reason") else "decide"
        )
        g.add_conditional_edges(
            "decide", lambda s: "final_report" if s.get("stop_reason") else "repair"
        )
        g.add_conditional_edges(
            "repair", lambda s: "contract_check" if s.get("pending") else "validate"
        )
        g.add_edge("final_report", END)
        return g.compile()

    def run(self, ds: Dataset, contract: Contract) -> dict:
        self.budget.started = time.time()
        state = self.graph().invoke(
            {"step": 0, "version": Version(ds, contract), "history": [], "pending": None},
            {"recursion_limit": 40 * (self.budget.max_steps + 2)},
        )
        return state["result"]


def _f(x) -> str:
    return "crash" if x is None else f"{x:.4f}"


def run_agent(
    ds: Dataset,
    contract: Contract,
    classes: list[str],
    embed: Callable[[Dataset], dict],
    policy=None,
    budget: Budget | None = None,
    run_dir: Path | None = None,
    seed: int = 42,
    echo: bool = True,
    reference: Reference | None = None,
    skills: SkillLibrary | None = None,
) -> dict:
    run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    agent = Agent(
        classes,
        embed,
        policy or RulePolicy(),
        budget or Budget(),
        seed,
        Tracer(run_dir, echo=echo),
        reference=reference,
        skills=skills,
    )
    result = agent.run(ds, contract) | {"run_id": run_id}
    agent.tracer.write("report.json", _json(result))
    agent.tracer.write("report.md", to_markdown(result))
    return result


def _json(obj) -> str:
    import json

    from shagent.agent.trace import _plain

    return json.dumps(_plain(obj), indent=2, default=str)


def to_markdown(r: dict, title: str = "Agent run") -> str:
    out = [
        f"# {title}",
        "",
        f"Policy `{r['policy']}`, stopped after {r['steps']} repair steps: **{r['stop_reason']}**.",
        "",
        "| | Val macro-F1 | Test macro-F1 (locked) |",
        "|---|---|---|",
        f"| before | {_f(r['initial']['val_macro_f1'])} | {_f(r['initial']['test_macro_f1'])} |",
        f"| after | {_f(r['final']['val_macro_f1'])} | {_f(r['final']['test_macro_f1'])} |",
        "",
        "## Steps",
        "",
        "| Step | Action | Target | Δ val F1 | Result |",
        "|---|---|---|---|---|",
    ]
    for h in r["history"]:
        if not h["action"]:
            continue
        imp = "—" if h["improvement"] is None else f"{h['improvement']:+.4f}"
        res = "kept" if h["success"] else ("rolled back" if h["rolled_back"] else "skipped")
        out.append(f"| {h['step']} | {h['action']} | {h['target'] or '—'} | {imp} | {res} |")
    out += ["", "## Changes kept", ""] + [f"- {c}" for c in r["changelog"] or ["none"]]
    b = r["budget"]
    out += ["", f"LLM calls {b['llm_calls']}, tokens {b['tokens']}, wall time {b['seconds']}s.", ""]
    return "\n".join(out)


__all__ = ["ACTIONS", "Agent", "run_agent", "to_markdown"]
