"""Skill library: generated repairs that worked, saved for reuse (BUILD_PLAN 14.2.5).

A skill stores the repair code, a description, where it applied, and the *signature*
of the signals that triggered it (which columns changed and how; which slices had
more errors). When similar signals appear again, the agent reuses the skill instead
of asking the LLM to write it again. The rule policy can reuse skills too, so the
system gets better over time even without an LLM.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from shagent.diagnostics.base import Finding


class Skill(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    description: str
    kind: str  # "table" | "image"
    code: str
    where: list | dict | None = None
    scope: str = "train"
    target: str | None = None
    signature: list[str] = Field(default_factory=list)
    result: dict = Field(default_factory=dict)
    uses: int = 0
    created: float = Field(default_factory=time.time)


def signature(f: Finding) -> list[str]:
    """Fault-agnostic description of *what changed*, used for retrieval."""
    if f.diagnostic == "profile_shift":
        return sorted({f"shift|{s['column']}|{s['metric']}" for s in f.evidence.get("signals", [])})
    if f.diagnostic == "error_slices":
        return sorted({f"slice|{s['kind']}|{s['slice']}" for s in f.evidence.get("slices", [])})
    return sorted({f"{f.diagnostic}|{c}" for c in f.columns})


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


class SkillLibrary:
    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.skills: list[Skill] = []
        if path is not None and path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.skills = [Skill.model_validate(s) for s in data]

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps([s.model_dump() for s in self.skills], indent=2), encoding="utf-8"
            )

    def add(self, skill: Skill) -> Skill:
        self.skills = [s for s in self.skills if s.code != skill.code] + [skill]
        self.save()
        return skill

    def get(self, skill_id: str) -> Skill | None:
        return next((s for s in self.skills if s.id == skill_id), None)

    def match(self, sig: list[str], min_similarity: float = 0.5) -> list[Skill]:
        scored = [(jaccard(sig, s.signature), s) for s in self.skills]
        return [s for score, s in sorted(scored, key=lambda t: -t[0]) if score >= min_similarity]

    def used(self, skill_id: str) -> None:
        s = self.get(skill_id)
        if s is not None:
            s.uses += 1
            self.save()
