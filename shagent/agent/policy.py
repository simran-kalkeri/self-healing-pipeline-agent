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

from shagent.agent.llm import LLMClient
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
]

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


def remaining(target: str, memory: Memory) -> list[tuple[str, dict]]:
    tried = set(memory.tried.get(target, []))
    return [
        (a, p)
        for a, p in PLAYBOOK.get(target, [])
        if action_key(a, p) not in tried and a not in memory.ineffective
    ]


def open_targets(obs: Observation) -> list[str]:
    m = obs.memory
    fired = {f.diagnostic for f in obs.report.open_findings()}
    return [d for d in PRIORITY if d in fired and d not in m.handled and d not in m.gave_up]


class RulePolicy:
    name = "rules"

    def decide(self, obs: Observation) -> Decision:
        by_name = {f.diagnostic: f for f in obs.report.findings}
        for target in open_targets(obs):
            options = remaining(target, obs.memory)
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
        options = [a for a in ACTIONS if a != "STOP" and a not in obs.memory.ineffective]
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
            and remaining("schema_check", obs.memory)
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
        if d.action == "STOP" and open_ and any(remaining(t, obs.memory) for t in open_):
            d.note = "LLM stopped with open findings"
        return d

    def decide(self, obs: Observation) -> Decision:
        system, user = self.prompt(obs)
        self.last_prompt = user
        error = None
        for _ in range(2):  # one retry with the validation error fed back
            if obs.budget.exceeded(obs.step):
                break
            msg = user if error is None else f"{user}\n\nYour previous answer was invalid: {error}"
            try:
                text, tokens = self.client.complete(system, msg)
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
