"""Hypothesis -> test -> fix, for problems no known tool explains (BUILD_PLAN 14.2).

Round 1: the LLM sees the unexplained signals (profile shift, error slices) and a few
sample rows from the flagged slice, and proposes 1-3 hypotheses, each with a test
picked from a menu of read-only analysis tools.
Round 2: the tests run here (never as LLM code), the results go back, and the LLM
rejects or keeps each hypothesis and chooses: an existing repair, a generated repair
(code for the sandbox), or ESCALATE.

The LLM sees aggregated statistics and at most a handful of example rows; emails and
phone numbers are scrubbed from those rows first.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from shagent.agent.llm import RateLimited
from shagent.agent.schemas import Decision
from shagent.generic.conditions import describe, mask
from shagent.generic.view import numeric_columns

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def scrub(text):
    if not isinstance(text, str):
        return text
    return PHONE.sub("<phone>", EMAIL.sub("<email>", text))


# read-only analysis tools -------------------------------------------------------------
class Tools:
    def __init__(
        self,
        view: pd.DataFrame,
        items: pd.DataFrame,
        id_col: str,
        text_col: str,
        val_ids=None,
        val_wrong=None,
        reference=None,
        share_rows: bool = True,
    ) -> None:
        self.view, self.items, self.id_col, self.text_col = view, items, id_col, text_col
        self.ref = reference
        self.share_rows = share_rows
        self.wrong = None
        if val_ids is not None:
            self.wrong = pd.Series(val_wrong, index=val_ids)

    def _part(self, spec) -> pd.DataFrame:
        if isinstance(spec, str):  # "train" -> {"split": "train"}
            spec = {"split": spec}
        spec = spec or {}
        v = self.view
        if spec.get("split"):
            v = v[v["split"] == spec["split"]]
        return v[mask(v, spec.get("where"))]

    def reference(self, column: str, split: str = "train") -> dict:
        """The healthy reference profile of a view column (what it looked like before)."""
        if self.ref is None:
            return {"error": "no reference profile"}
        r = self.ref.profile.get(split, {}).get(column)
        if r is None:
            return {"error": f"{column!r} is not in the reference"}
        if r["type"] == "cat":
            top = sorted(r["freq"].items(), key=lambda kv: -kv[1])[:12]
            return {"values": {k: round(v, 3) for k, v in top}}
        q = r.get("quantiles")
        return {"quantiles": [round(float(x), 4) for x in q] if q else None,
                "null": r.get("null")}  # fmt: skip

    def compare(self, column: str, a=None, b=None, **_ignored) -> dict:
        out = {}
        for name, spec in (("a", a), ("b", b)):
            part = self._part(spec)
            s = part[column]
            if column in numeric_columns(self.view):
                x = s.dropna()
                out[name] = {
                    "n": len(s),
                    "null": round(float(s.isna().mean()), 4),
                    "quantiles_5_50_95": np.quantile(x, [0.05, 0.5, 0.95]).round(4).tolist()
                    if len(x)
                    else None,
                    "mean": round(float(x.mean()), 4) if len(x) else None,
                }
            else:
                out[name] = {
                    "n": len(s),
                    "top": s.value_counts(normalize=True).head(8).round(3).to_dict(),
                }
        return out

    def error_rate(self, where=None, **_ignored) -> dict:
        if self.wrong is None:
            return {"error": "no trained model"}
        val = self.view[self.view["split"] == "val"]
        m = mask(val, where)
        w = self.wrong.reindex(val.index).to_numpy(dtype=float)
        return {
            "inside": {
                "n": int(m.sum()),
                "error": round(float(np.nanmean(w[m])), 4) if m.any() else None,
            },
            "outside": {
                "n": int((~m).sum()),
                "error": round(float(np.nanmean(w[~m])), 4) if (~m).any() else None,
            },
        }

    def value_counts(self, column: str, split: str = "train", where=None, **_ignored) -> dict:
        part = self._part({"split": split, "where": where})
        return part[column].value_counts().head(12).to_dict()

    def crosstab(self, column: str, split: str = "train", where=None, **_ignored) -> dict:
        part = self._part({"split": split, "where": where})
        tab = pd.crosstab(part[column], part["label"], normalize="index")
        out = {}
        for value in part[column].value_counts().head(6).index:
            row = tab.loc[value].sort_values(ascending=False).head(3)
            out[str(value)] = {k: round(float(x), 3) for k, x in row.items()}
        return out

    def sample_rows(self, where=None, split: str = "train", n: int = 5, **_ignored) -> list:
        if not self.share_rows:
            return []  # privacy setting: only aggregates may leave
        part = self._part({"split": split, "where": where})
        pick = part.sample(min(n, 5, len(part)), random_state=0) if len(part) else part
        text = self.items.set_index(self.id_col)[self.text_col]
        rows = []
        for item_id, r in pick.iterrows():
            row = {"id": item_id, "text": scrub(text.get(item_id))}
            row |= {
                k: (round(v, 3) if isinstance(v, float) else v)
                for k, v in r.items()
                if k != "split"
            }
            rows.append(row)
        return rows

    def run(self, test: dict) -> dict:
        if not isinstance(test, dict):
            return {"error": "a test must be an object with tool and args"}
        tool, args = test.get("tool"), test.get("args", {}) or {}
        fn = {
            "compare": self.compare,
            "error_rate": self.error_rate,
            "value_counts": self.value_counts,
            "crosstab": self.crosstab,
            "sample_rows": self.sample_rows,
            "reference": self.reference,
        }.get(tool)
        if fn is None:
            return {"error": f"unknown tool {tool!r}"}
        try:
            return {"result": fn(**args)}
        except Exception as exc:  # a bad test is reported back, not fatal
            return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


TOOLS_DOC = """Read-only test tools (conditions: {"column": c, "op": "==|!=|<|<=|>|>=|in|isnull",
"value": v} or a list of them; parts: {"split": "train|val", "where": condition}):
- compare(column, a, b): distribution of a view column in part a vs part b
- error_rate(where): val error rate of the current model inside vs outside a condition
- value_counts(column, split, where)
- crosstab(column, split, where): label shares per value of a column
- sample_rows(where, split, n<=5): example rows (text + view columns)
- reference(column, split): the column in the healthy reference profile (values or quantiles)
Example: {"tool": "value_counts", "args": {"column": "gender", "split": "train",
"where": {"column": "label", "op": "in", "value": ["Shirts"]}}}"""

ROUND1 = """You investigate a problem in an ML dataset that no known diagnostic explains. \
You see fault-agnostic signals: changes vs a healthy reference profile and slices where \
the model (or out-of-fold label checks) got worse. View columns: tabular columns, \
"label", text_* (words, chars, nonascii, digits, upper, oov = share of unknown words, \
missing), image_* (brightness, contrast, r, g, b, saturation, sharpness, noise, \
blockiness, corner, width, height, missing).

{tools}

Propose 1-3 hypotheses about what broke, each with ONE test. Reply with ONLY JSON:
{{"hypotheses": [{{"id": "h1", "statement": "...", "test": {{"tool": "...", "args": {{}}}}}}]}}"""

ROUND2 = """You proposed hypotheses and the tests ran. Decide what to do.

Options:
- an existing action from: {actions}
- GENERATED_REPAIR with params {{"kind": "table"|"image", "code": "...", "description": \
"...", "where": condition or null (null = the flagged rows), "scope": "train"|"train_val"|"all", \
"target": "profile_shift"|"error_slices"}}. Table code defines repair(df) -> df: it gets \
the raw rows (all dataset columns) and must return the same rows and columns. Image code \
defines transform(img) -> img (PIL). Allowed imports: pandas, numpy, re, math, datetime, \
PIL. No file, network or system access. Only touch what the evidence supports; never \
change the label column unless the evidence is about labels.
  Mitigations (reweighting, class weights, resampling) suit a real change in which data \
was sampled; they cannot fix values that were corrupted or re-encoded. When the tests \
show corrupted values and the correct ones can be recovered from the rows themselves, \
write a GENERATED_REPAIR that restores them; when they cannot be recovered, prefer an \
existing action that removes their influence, or ESCALATE.
- ESCALATE when no hypothesis survived or the signal cannot be fixed from the data \
(e.g. information that is truly gone).

Raw dataset columns: {columns}

Reply with ONLY JSON:
{{"verdicts": [{{"id": "h1", "supported": true, "why": "..."}}], "diagnosis": "...", \
"action": "...", "params": {{}}, "confidence": 0.0}}"""


def _parse(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    return json.loads(m.group(1) if m else text)


def investigate(
    llm,
    budget,
    step: int,
    findings: dict,
    tools: Tools,
    actions: list[str],
    raw_columns: list[str],
    trace=None,
) -> tuple[Decision, dict]:
    """Two LLM rounds. Returns the decision and a record of the investigation."""
    unknown = {
        n: f for n, f in findings.items() if n in ("profile_shift", "error_slices") and f.fired
    }
    context = {
        n: {
            "summary": f.summary,
            "columns": f.columns,
            "evidence": f.evidence,
            "n_flagged_rows": len(f.rows),
        }
        for n, f in unknown.items()
    }
    if getattr(tools, "ref", None) is not None:
        cols = []
        for f in unknown.values():
            for sig in f.evidence.get("signals", []):
                if sig.get("column") and sig["column"] not in cols:
                    cols.append(sig["column"])
        context["reference_vs_now"] = {
            c: {"reference": tools.reference(c), "now_train": tools.run(
                {"tool": "value_counts" if c not in numeric_columns(tools.view) else "compare",
                 "args": {"column": c, "split": "train"} if c not in numeric_columns(tools.view)
                 else {"column": c, "a": "train", "b": "val"}})}
            for c in cols[:4]
        }  # fmt: skip
    flagged = next((f.rows for f in unknown.values() if f.rows), [])
    samples = (
        tools.sample_rows({"column": "id", "op": "in", "value": flagged[:200]}, None)
        if flagged
        else []
    )
    record: dict = {"signals": context, "samples": samples}

    def ask(system, user):
        text, tokens = llm.complete(system, user)
        budget.llm_calls += 1
        budget.tokens += tokens
        return _parse(text)

    user1 = json.dumps({"signals": context, "flagged_examples": samples}, default=str)
    try:
        h = ask(ROUND1.format(tools=TOOLS_DOC), user1)
        hyps = [x for x in h.get("hypotheses", []) if isinstance(x, dict)][:3]
    except RateLimited:
        raise
    except Exception as exc:
        record["error"] = f"round 1 failed: {type(exc).__name__}: {str(exc)[:300]}"
        return _escalate("investigation failed (no valid hypotheses)", record), record
    for hyp in hyps:
        hyp["result"] = tools.run(hyp.get("test", {}))
    record["hypotheses"] = hyps
    if trace:
        trace(
            "investigate",
            step,
            f"{len(hyps)} hypotheses: " + " | ".join(h.get("statement", "")[:80] for h in hyps),
            hypotheses=hyps,
        )

    user2 = json.dumps({"signals": context, "hypotheses": hyps}, default=str)
    system2 = ROUND2.format(
        actions=", ".join(a for a in actions if a not in ("GENERATED_REPAIR", "ESCALATE")),
        columns=raw_columns,
    )
    try:
        d = ask(system2, user2)
        record["verdicts"] = [v for v in d.get("verdicts", []) if isinstance(v, dict)]
        decision = Decision(
            diagnosis=d.get("diagnosis", ""),
            action=d.get("action", "ESCALATE"),
            params=d.get("params", {}) or {},
            confidence=d.get("confidence", 0.5),
            evidence=[f"{n}.evidence" for n in unknown],
            source="llm",
            target=(d.get("params") or {}).get("target") or next(iter(unknown), None),
        )
    except RateLimited:
        raise
    except Exception as exc:
        record["error"] = f"round 2 failed: {type(exc).__name__}: {str(exc)[:300]}"
        return _escalate("investigation failed (no valid decision)", record), record
    if decision.action == "GENERATED_REPAIR":
        w = decision.params.get("where")
        record["repair_rows"] = describe(w) if w else "flagged rows"
    return decision, record


def _escalate(why: str, record: dict) -> Decision:
    return Decision(
        diagnosis=why, action="ESCALATE", source="llm", confidence=0.2, note=record.get("error", "")
    )
