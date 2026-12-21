"""Policies for the ``decide`` node.

- ``RulePolicy``: the hand-written baseline. Works through open findings in a fixed
  priority order and tries each finding's playbook actions in turn.
- ``LLMPolicy``: an LLM reads the report, history and action scores and returns a
  ``Decision`` (validated by Pydantic). Hard guardrails can override it, and any
  invalid answer falls back to the rules, so a bad or missing LLM never breaks a run.
- ``RandomPolicy``: a random valid action each loop (a benchmark baseline).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from shagent.agent.llm import LLMClient, RateLimited
from shagent.agent.memory import Memory
from shagent.agent.schemas import Budget, Decision, DiagnosticReport, StepRecord
from shagent.repairs.actions import ACTIONS

# structural problems first, then problems that distort what the later tools measure
PRIORITY = [
    "schema_check",
    "leakage",
    "missing_modality",
    "image_quality",
    "shortcut",
    "label_issues",
    "drift",
    "class_balance",
    # fault-agnostic signals last: only once no known tool explains what is going on
    "profile_shift",
    "error_slices",
]
UNKNOWN = ("profile_shift", "error_slices")

PLAYBOOK: dict[str, list[tuple[str, dict]]] = {
    "schema_check": [("REPAIR_SCHEMA", {})],
    "leakage": [("DEDUPLICATE", {})],
    "missing_modality": [("MODALITY_DROPOUT_TRAINING", {"rate": 0.25})],
    "image_quality": [("DROP_CORRUPT_IMAGES", {})],
    "shortcut": [("DROP_FEATURE", {"mode": "values"}), ("DROP_FEATURE", {"mode": "column"})],
    "label_issues": [
        ("RELABEL_OR_DROP_NOISY", {"mode": "hybrid", "min_confidence": 0.6}),
        ("RELABEL_OR_DROP_NOISY", {"mode": "drop"}),
    ],
    "drift": [("IMPORTANCE_REWEIGHT", {"clip": 10.0})],
    "class_balance": [("CLASS_WEIGHTS", {}), ("RESAMPLE_TRAIN_ONLY", {})],
}


def action_key(action: str, params: dict) -> str:
    return action + (json.dumps(params, sort_keys=True) if params else "")


@dataclass
class Observation:
    report: DiagnosticReport
    history: list[StepRecord]
    memory: Memory
    budget: Budget
    step: int
    findings: dict | None = None  # full Finding objects (rows, evidence)
    skills: object | None = None  # SkillLibrary
    tools: object | None = None  # investigate.Tools over the current view
    raw_columns: list[str] = field(default_factory=list)
    trace: object | None = None


def playbook(target: str, obs: Observation) -> list[tuple[str, dict]]:
    """Known findings have a fixed playbook. Unknown signals: reuse a saved skill whose
    signature matches, otherwise escalate to a human (the rules cannot write code)."""
    if target in UNKNOWN:
        from shagent.agent.skills import signature

        opts = []
        f = (obs.findings or {}).get(target)
        if obs.skills is not None and f is not None:
            opts = [
                ("GENERATED_REPAIR", {"skill_id": sk.id, "target": target})
                for sk in obs.skills.match(signature(f))
            ]
        return [*opts, ("ESCALATE", {})]
    return PLAYBOOK.get(target, [])


def remaining(target: str, obs: Observation) -> list[tuple[str, dict]]:
    memory = obs.memory
    tried = set(memory.tried.get(target, []))
    return [
        (a, p)
        for a, p in playbook(target, obs)
        if action_key(a, p) not in tried and a not in memory.ineffective
    ]


# changes in distribution *shape* that a mitigation (reweighting, class weights) accounts
# for; structural changes (new values, nulls, out-of-range values) are not explained by it
SHAPE_METRICS = ("value shares (PSI)", "distribution (KS)", "embeddings vs reference (AUC)")


def known_columns(name: str, f) -> set[str]:
    return {"label"} if name in ("label_issues", "class_balance") else set(f.columns)


def _known_live(name: str, memory: Memory) -> bool:
    tried = set(memory.tried.get(name, []))
    return any(
        action_key(a, p) not in tried and a not in memory.ineffective
        for a, p in PLAYBOOK.get(name, [])
    )


def explained(name: str, f, findings: dict, memory: Memory) -> bool:
    """Is a fired generic signal a side effect of a fault a known tool deals with?

    A known finding explains its columns completely while it still has repairs to try,
    or once a repair fixed it (memory.explained). A mitigated finding (handled) only
    explains shape changes on its columns."""
    if name not in UNKNOWN or not f.fired:
        return False
    full, shape = set(memory.explained), set()
    for n, k in findings.items():
        if n in UNKNOWN or not k.fired:
            continue
        if n in memory.handled:
            shape |= known_columns(n, k)
        elif n not in memory.gave_up and _known_live(n, memory):
            full |= known_columns(n, k)
    if name == "profile_shift":
        sigs = f.evidence.get("signals", [])
        return bool(sigs) and all(
            sig["base"] in full or (sig["base"] in shape and sig["metric"] in SHAPE_METRICS)
            for sig in sigs
        )
    known = full | shape
    return bool(known) and (not f.columns or set(f.columns) <= known)


def open_targets(obs: Observation) -> list[str]:
    m = obs.memory
    fired = {f.diagnostic for f in obs.report.findings if f.fired}
    out = []
    for d in PRIORITY:
        if d not in fired or d in m.handled or d in m.gave_up:
            continue
        if (
            d in UNKNOWN
            and obs.findings
            and d in obs.findings
            and explained(d, obs.findings[d], obs.findings, m)
        ):
            continue
        out.append(d)
    return out


class RulePolicy:
    name = "rules"

    def decide(self, obs: Observation) -> Decision:
        by_name = {f.diagnostic: f for f in obs.report.findings}
        for target in open_targets(obs):
            options = remaining(target, obs)
            if not options:
                obs.memory.gave_up.add(target)
                continue
            action, params = options[0]
            return Decision(
                diagnosis=f"{target}: {by_name[target].summary}",
                evidence=[f"{target}.fired", f"{target}.summary"],
                action=action,
                params=params,
                target=target,
                confidence=0.8,
                source="rules",
            )
        if obs.report.eval and obs.report.eval.crashed:
            return Decision(
                diagnosis=f"training crashes: {obs.report.eval.crashed}",
                action="STOP",
                source="rules",
                confidence=0.3,
                note="no known fix; escalate",
            )
        return Decision(
            diagnosis="no open findings left that a known repair addresses",
            action="STOP",
            source="rules",
            confidence=0.9,
        )


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def decide(self, obs: Observation) -> Decision:
        options = [
            a
            for a in ACTIONS
            if a not in ("STOP", "ESCALATE", "GENERATED_REPAIR") and a not in obs.memory.ineffective
        ]
        action = str(self.rng.choice(options))
        targets = ACTIONS[action].targets
        return Decision(
            diagnosis="random baseline",
            action=action,
            target=targets[0] if targets else None,
            source="random",
        )


SYSTEM_PROMPT = """You are the decision step of a self-healing ML agent. A multimodal classifier \
(image + text + tabular) is trained on a dataset that may be broken. Diagnostic tools have \
inspected the train and val splits; you see only their report, never raw data. Choose ONE \
repair action for this step.

Guidance:
1. Structural problems first: if schema_check fired, REPAIR_SCHEMA (the pipeline may crash).
2. Then problems that distort measurement or the other tools: leakage, missing_modality, \
image_quality, shortcut. Then label_issues, then drift and class_balance.
3. A finding marked handled=true already has a mitigation; do not target it again.
4. Never choose an action listed in memory.ineffective, and do not repeat an action+params \
already listed in memory.tried for the same target.
5. Some tools fire as a side effect of another fault (e.g. corrupted images also look like \
image drift; dropping a subgroup changes class shares). Fix the root cause first; the side \
effect often disappears on the next diagnosis.
6. Choose params deliberately (how much, not just what). Row drops are capped by \
drop_budget_left.
7. If no fired finding remains that an action can address, choose STOP.

Actions (name: what it does; params JSON schema; diagnostics it addresses):
{actions}

Reply with ONLY a JSON object:
{{"diagnosis": "one sentence root cause", "evidence": ["report fields you relied on, e.g. \
label_issues.score"], "action": "ACTION_NAME", "params": {{}}, "target": "diagnostic name or \
null", "confidence": 0.0}}"""


def _actions_text() -> str:
    lines = []
    for name, spec in ACTIONS.items():
        props = spec.params.model_json_schema().get("properties", {})
        params = {
            k: {
                kk: vv
                for kk, vv in v.items()
                if kk in ("type", "enum", "default", "minimum", "maximum", "anyOf")
            }
            for k, v in props.items()
        }
        lines.append(
            f"- {name}: {spec.description}; params {json.dumps(params)}; "
            f"targets {list(spec.targets)}"
        )
    return "\n".join(lines)


def _parse(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    return json.loads(text)


@dataclass
class LLMPolicy:
    client: LLMClient
    fallback: RulePolicy = field(default_factory=RulePolicy)
    use_memory: bool = True  # False = the "agent without memory" ablation
    name: str = "llm"
    last_prompt: str = ""
    investigations: list = field(default_factory=list)

    def prompt(self, obs: Observation) -> tuple[str, str]:
        system = SYSTEM_PROMPT.format(actions=_actions_text())
        user = {
            "report": json.loads(obs.report.to_prompt()),
            "budget_left": obs.budget.left(obs.step),
        }
        if self.use_memory:
            user["memory"] = obs.memory.snapshot()
            user["history"] = [h.model_dump(exclude={"changes"}) for h in obs.history[-6:]]
        return system, json.dumps(user, default=str, separators=(",", ":"))

    def _validate(self, d: Decision, obs: Observation) -> str | None:
        if d.action not in ACTIONS:
            return f"unknown action {d.action!r}"
        if d.action == "GENERATED_REPAIR" and not (
            d.params.get("code") or d.params.get("skill_id")
        ):
            return "GENERATED_REPAIR needs code (or a skill_id); use an existing action"
        if d.action in obs.memory.ineffective:
            return f"{d.action} is ineffective in this run"
        if d.target and d.target not in PRIORITY:
            return f"unknown target {d.target!r}"
        if d.target and action_key(d.action, d.params) in obs.memory.tried.get(d.target, []):
            return f"{d.action} with these params was already tried for {d.target}"
        try:
            ACTIONS[d.action].params.model_validate(d.params)
        except Exception as exc:
            return f"invalid params: {exc}"
        return None

    def _guardrail(self, d: Decision, obs: Observation) -> Decision:
        open_ = open_targets(obs)
        if (
            "schema_check" in open_
            and d.action != "REPAIR_SCHEMA"
            and remaining("schema_check", obs)
        ):
            return Decision(
                diagnosis="contract violations must be fixed first",
                evidence=["schema_check.fired"],
                action="REPAIR_SCHEMA",
                target="schema_check",
                source="guardrail",
                confidence=1.0,
                note=f"overrode LLM choice {d.action}",
            )
        if d.action == "STOP" and open_ and any(remaining(t, obs) for t in open_):
            d.note = "LLM stopped with open findings"
        return d

    def _unknown(self, obs: Observation, target: str) -> Decision:
        """No known tool explains the problem: reuse a skill, else investigate."""
        from shagent.agent.investigate import investigate

        skills = [o for o in remaining(target, obs) if o[0] == "GENERATED_REPAIR"]
        if skills:
            action, params = skills[0]
            return Decision(
                diagnosis=f"{target}: signals match a saved skill",
                evidence=[f"{target}.evidence"],
                action=action,
                params=params,
                target=target,
                source="skill",
                confidence=0.7,
            )
        if obs.tools is None or obs.budget.exceeded(obs.step):
            d = self.fallback.decide(obs)
            d.source, d.note = "fallback", "cannot investigate (no view or budget)"
            return d
        try:
            d, record = investigate(
                self.client,
                obs.budget,
                obs.step,
                obs.findings or {},
                obs.tools,
                list(ACTIONS),
                obs.raw_columns,
                obs.trace,
            )
        except RateLimited:  # a benchmark must not silently become a rules run
            raise
        except Exception as exc:  # outage during the investigation
            d, record = None, {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        self.investigations.append(record)
        if record.get("error") and obs.trace:
            obs.trace("investigate", obs.step, f"investigation failed: {record['error']}")
        error = "investigation failed" if d is None else self._validate(d, obs)
        if error is None:
            return self._guardrail(d, obs)
        d = self.fallback.decide(obs)
        d.source, d.note = "fallback", error
        return d

    def decide(self, obs: Observation) -> Decision:
        open_ = open_targets(obs)
        if open_ and all(t in UNKNOWN for t in open_):
            return self._unknown(obs, open_[0])
        system, user = self.prompt(obs)
        self.last_prompt = user
        error = None
        for _ in range(2):  # one retry with the validation error fed back
            if obs.budget.exceeded(obs.step):
                break
            msg = user if error is None else f"{user}\n\nYour previous answer was invalid: {error}"
            try:
                text, tokens = self.client.complete(system, msg)
            except RateLimited:
                raise
            except Exception as exc:  # outage / timeout -> rules
                error = f"LLM call failed: {type(exc).__name__}"
                break
            obs.budget.llm_calls += 1
            obs.budget.tokens += tokens
            try:
                d = Decision.model_validate({**_parse(text), "source": "llm"})
            except Exception as exc:
                error = f"not a valid Decision: {str(exc)[:200]}"
                continue
            error = self._validate(d, obs)
            if error is None:
                return self._guardrail(d, obs)
        d = self.fallback.decide(obs)
        d.source, d.note = "fallback", error or "budget exhausted"
        return d
