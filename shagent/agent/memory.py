"""Judging a repair and keeping action scores (the fixed v3 memory).

v3 had two bugs: the score formula did not match the README, and the first
attempt was measured from F1 = 0.0. Here every repair is measured against the
version it was applied to, in the very next loop, with one formula:

    improvement = val_F1(after) - val_F1(before)
    success  -> score += max(improvement, 0) + 0.01·resolved + 0.05·structural
    failure  -> score -= 0.01 + max(-improvement, 0)        (and the repair is rolled back)

*structural* = the pipeline crashed before and trains now. An action that fails
twice is INEFFECTIVE and is never chosen again in this run.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from shagent.repairs.actions import ACTIONS

TOLERANCE = 0.003  # val macro-F1 change treated as noise
RESOLVE_CREDIT = 0.01
STRUCTURAL_CREDIT = 0.05
FAIL_PENALTY = 0.01
INEFFECTIVE_AFTER = 2


@dataclass
class Verdict:
    success: bool
    improvement: float | None
    resolved: bool
    structural: bool
    reason: str


def judge(
    action: str,
    f1_before: float | None,
    f1_after: float | None,
    target_fired_before: bool,
    target_fired_after: bool,
) -> Verdict:
    spec = ACTIONS[action]
    if f1_after is None:
        return Verdict(False, None, False, False, "pipeline crashes after the repair")
    if f1_before is None:
        return Verdict(True, None, True, True, "pipeline trains again")
    imp = f1_after - f1_before
    if spec.kind == "mitigate":
        ok = imp >= -TOLERANCE
        return Verdict(ok, imp, ok, False, "mitigation kept" if ok else "val F1 dropped")
    if spec.kind == "model":
        ok = imp > TOLERANCE
        return Verdict(ok, imp, False, False, "val F1 improved" if ok else "no val gain")
    resolved = target_fired_before and not target_fired_after
    if spec.judged_by_finding_only:
        return Verdict(
            resolved,
            imp,
            resolved,
            False,
            "finding resolved" if resolved else "finding still fires",
        )
    ok = (resolved and imp >= -TOLERANCE) or imp > TOLERANCE
    reason = (
        ("finding resolved" if resolved else "val F1 improved")
        if ok
        else ("val F1 dropped" if imp < -TOLERANCE else "finding still fires, no val gain")
    )
    return Verdict(ok, imp, resolved, False, reason)


@dataclass
class Memory:
    scores: dict[str, float] = field(default_factory=dict)
    successes: dict[str, int] = field(default_factory=dict)
    failures: dict[str, int] = field(default_factory=dict)
    tried: dict[str, list[str]] = field(default_factory=dict)  # target -> actions tried
    handled: set[str] = field(default_factory=set)  # mitigated (finding may still fire)
    resolved: set[str] = field(default_factory=set)
    gave_up: set[str] = field(default_factory=set)
    # columns/modalities a known tool has already explained (or a kept repair changed);
    # generic signals limited to these are side effects, not a new problem
    explained: set[str] = field(default_factory=set)

    @property
    def ineffective(self) -> list[str]:
        return sorted(a for a, n in self.failures.items() if n >= INEFFECTIVE_AFTER)

    def update(self, action: str, target: str | None, v: Verdict, key: str | None = None) -> float:
        imp = v.improvement or 0.0
        if v.success:
            delta = max(imp, 0.0) + RESOLVE_CREDIT * v.resolved + STRUCTURAL_CREDIT * v.structural
            self.successes[action] = self.successes.get(action, 0) + 1
            if target:
                if ACTIONS[action].kind == "mitigate":
                    self.handled.add(target)
                elif v.resolved:
                    self.resolved.add(target)
        else:
            delta = -(FAIL_PENALTY + max(-imp, 0.0))
            self.failures[action] = self.failures.get(action, 0) + 1
        self.scores[action] = round(self.scores.get(action, 0.0) + delta, 4)
        if target:
            self.tried.setdefault(target, []).append(key or action)
        return delta

    def snapshot(self) -> dict:
        return {
            "scores": self.scores,
            "ineffective": self.ineffective,
            "tried": self.tried,
            "handled": sorted(self.handled),
            "resolved": sorted(self.resolved),
            "gave_up": sorted(self.gave_up),
            "explained": sorted(self.explained),
        }
