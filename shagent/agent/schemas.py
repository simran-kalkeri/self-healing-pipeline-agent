"""Pydantic schemas passed between the agent's nodes.

The policy (rules or LLM) never sees raw data: only a ``DiagnosticReport``
(compact JSON, ~1-2k tokens), the step history and the action scores.
"""

from __future__ import annotations

import json
import time
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from shagent.diagnostics.base import Finding


def _short(value, limit: int = 300):
    text = json.dumps(value, default=str)
    return value if len(text) <= limit else text[:limit] + "..."


class FindingSummary(BaseModel):
    diagnostic: str
    fired: bool
    handled: bool = False  # a mitigation was already applied for it
    fault_hint: str
    score: float
    summary: str
    n_rows: int = 0
    columns: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    evidence: dict = Field(default_factory=dict)

    @classmethod
    def of(cls, f: Finding, handled: bool = False) -> FindingSummary:
        return cls(
            diagnostic=f.diagnostic,
            fired=f.fired,
            handled=handled,
            fault_hint=f.fault_hint,
            score=round(f.score, 4),
            summary=f.summary,
            n_rows=len(f.rows),
            columns=f.columns,
            classes=f.classes[:10],
            evidence={k: _short(v) for k, v in f.evidence.items()},
        )


class EvalSummary(BaseModel):
    crashed: str | None = None
    val_macro_f1: float | None = None
    worst_classes: dict[str, float] = Field(default_factory=dict)
    worst_slices: dict[str, float] = Field(default_factory=dict)  # accuracy gap to overall


class DiagnosticReport(BaseModel):
    step: int
    version: str
    contract_ok: bool
    findings: list[FindingSummary]
    eval: EvalSummary | None = None
    train_rows: int = 0
    train_rows_dropped: int = 0
    drop_budget_left: int = 0

    def open_findings(self) -> list[FindingSummary]:
        return [f for f in self.findings if f.fired and not f.handled]

    def to_prompt(self) -> str:
        """Compact JSON for the LLM: full detail for fired findings, names for quiet ones."""
        data = self.model_dump(exclude={"findings"})
        data["fired"] = [f.model_dump() for f in self.findings if f.fired]
        data["quiet"] = [f.diagnostic for f in self.findings if not f.fired]
        return json.dumps(data, default=str, separators=(",", ":"))


class Decision(BaseModel):
    diagnosis: str
    evidence: list[str] = Field(default_factory=list)  # report fields the decision relies on
    action: str
    params: dict = Field(default_factory=dict)
    target: str | None = None  # the diagnostic this action addresses
    confidence: float = Field(0.5, ge=0.0, le=1.0)
    source: Literal["rules", "llm", "fallback", "random", "guardrail", "skill"] = "rules"
    note: str = ""
    rejected: bool = False  # a user declined it (approval mode)

    @field_validator("action")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


class StepRecord(BaseModel):
    step: int
    version: str
    action: str | None = None  # the action whose effect this step measured
    target: str | None = None
    val_macro_f1: float | None = None
    improvement: float | None = None
    resolved: bool | None = None
    success: bool | None = None
    rolled_back: bool = False
    changes: list[str] = Field(default_factory=list)
    fired: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    max_steps: int = 8
    max_llm_calls: int = 20
    max_tokens: int = 60_000
    max_seconds: float = 4 * 3600
    llm_calls: int = 0
    tokens: int = 0
    started: float = Field(default_factory=time.time)

    def exceeded(self, step: int) -> str | None:
        if step >= self.max_steps:
            return "MAX_STEPS"
        if self.llm_calls >= self.max_llm_calls:
            return "BUDGET_LLM_CALLS"
        if self.tokens >= self.max_tokens:
            return "BUDGET_TOKENS"
        if time.time() - self.started >= self.max_seconds:
            return "BUDGET_TIME"
        return None

    def left(self, step: int) -> dict:
        return {
            "steps": self.max_steps - step,
            "llm_calls": self.max_llm_calls - self.llm_calls,
            "tokens": self.max_tokens - self.tokens,
        }
