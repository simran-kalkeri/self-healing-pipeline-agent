"""Decision journal: approval mode, and resuming a run that stopped half way.

The loop is deterministic for a fixed dataset, seed and list of decisions. So instead of
serialising models and tables, a paused or crashed run is resumed by running it again and
replaying the recorded decisions; embeddings and LLM answers come from their caches.

Modes: ``auto`` applies every decision, ``approve`` raises ``ApprovalNeeded`` for each
decision that would change something, ``report`` records the first decision and stops.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from shagent.agent.schemas import Decision

Mode = Literal["auto", "approve", "report"]
NO_CHANGE = ("STOP", "ESCALATE")


class ApprovalNeeded(Exception):  # noqa: N818 - control flow, not an error
    def __init__(self, decision: Decision) -> None:
        super().__init__(f"{decision.action} needs approval")
        self.decision = decision


@dataclass
class Journal:
    mode: Mode = "auto"
    entries: list[dict] = field(default_factory=list)
    save: Callable[[list[dict]], None] | None = None  # persist after every new decision
    _pos: int = 0

    @property
    def report_only(self) -> bool:
        return self.mode == "report"

    def next(self, policy, obs) -> Decision:
        if self._pos < len(self.entries):  # replay
            e = self.entries[self._pos]
            d = Decision.model_validate(e["decision"])
            obs.budget.llm_calls, obs.budget.tokens = e["llm_calls"], e["tokens"]
            if hasattr(policy, "investigations"):
                policy.investigations = list(e.get("investigations", []))
        else:
            d = policy.decide(obs)
            e = {
                "decision": d.model_dump(),
                "approved": None if self.mode == "approve" and d.action not in NO_CHANGE else True,
                "llm_calls": obs.budget.llm_calls,
                "tokens": obs.budget.tokens,
                "investigations": _plain(getattr(policy, "investigations", [])),
            }
            self.entries.append(e)
            if self.save:
                self.save(self.entries)
        if e["approved"] is None and not self.report_only:
            raise ApprovalNeeded(d)
        self._pos += 1
        d.rejected = e["approved"] is False
        return d

    def answer(self, approved: bool) -> Decision:
        """Record the user's answer to the waiting decision."""
        if not self.entries or self.entries[-1]["approved"] is not None:
            raise ValueError("no decision is waiting for approval")
        self.entries[-1]["approved"] = approved
        return Decision.model_validate(self.entries[-1]["decision"])


def _plain(obj):
    import json

    from shagent.agent.trace import _plain as plain

    return json.loads(json.dumps(plain(obj), default=str))
