"""GENERATED_REPAIR: apply repair code that the LLM wrote (or a saved skill).

The code runs in the sandbox on a copy of the selected rows. Its output is
accepted only if it passes these checks:

- same rows (no ids added or removed) and the same columns;
- the id column and every row outside the selected scope are unchanged;
- numeric contract columns stay numeric;
- at most ``MAX_CHANGED`` of the rows in scope change (no wholesale rewrite), and at least one does;
- when the rows were chosen by a condition rather than by the finding, at least
  half of the changed rows must be rows the finding flagged ("touch where the
  problem is").

The agent then keeps it only if the finding resolves or val F1 improves (judged
like any other ``resolve`` action), and a kept repair becomes a skill.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from shagent.generic.conditions import describe, mask
from shagent.repairs.base import RepairResult, Version
from shagent.repairs.sandbox import SandboxError, run_image, run_table

if TYPE_CHECKING:
    from shagent.repairs.actions import RepairInput

MAX_CHANGED = 0.8
SPLITS_OF = {"train": ("train",), "train_val": ("train", "val"), "all": ("train", "val", "test")}


class GeneratedParams(BaseModel):
    skill_id: str | None = None
    kind: Literal["table", "image"] = "table"
    code: str = ""
    description: str = ""
    where: list | dict | None = None  # condition on the view; default: the flagged rows
    scope: Literal["train", "train_val", "all"] = "train"
    target: Literal["profile_shift", "error_slices"] | None = None


def _skip(why: str, v: Version):
    return v, RepairResult(action="GENERATED_REPAIR", skipped=why)


def generated_repair(inp: RepairInput, p: GeneratedParams):
    v = inp.version
    skill = None
    if p.skill_id:
        skill = inp.skills.get(p.skill_id) if inp.skills is not None else None
        if skill is None:
            return _skip(f"no skill {p.skill_id!r}", v)
        p = GeneratedParams(
            kind=skill.kind,
            code=skill.code,
            description=skill.description,
            where=skill.where,
            scope=skill.scope,
            target=skill.target,
        )
    if not p.code.strip():
        return _skip("no code", v)

    ds, id_col = v.ds, v.ds.id_column
    split = ds.split_of().to_numpy()
    in_scope = np.isin(split, SPLITS_OF[p.scope])
    finding = (
        inp.findings.get(p.target)
        if p.target
        else next(
            (
                inp.findings[t]
                for t in ("profile_shift", "error_slices")
                if t in inp.findings and inp.findings[t].fired
            ),
            None,
        )
    )
    flagged = set(finding.rows) if finding is not None else set()
    ids = ds.items[id_col].to_numpy()
    if p.where:
        if inp.view is None:
            return _skip("no view to evaluate the condition on", v)
        try:
            chosen = set(inp.view.index[mask(inp.view, p.where)].tolist())
        except (KeyError, ValueError) as exc:
            return _skip(f"bad condition: {exc}", v)
        selected = in_scope & np.isin(ids, list(chosen))
    else:
        selected = in_scope & np.isin(ids, list(flagged))
    if not selected.any():
        return _skip(f"no rows match ({describe(p.where)}, scope {p.scope})", v)

    new_ds = ds.copy()
    try:
        if p.kind == "table":
            changed = _apply_table(new_ds, v, selected, p.code)
        else:
            changed = _apply_image(new_ds, v, selected, p.code)
    except SandboxError as exc:
        return _skip(f"sandbox: {exc}", v)
    except ValueError as exc:
        return _skip(f"output rejected: {exc}", v)

    n_changed = len(changed)
    if n_changed == 0:
        return _skip("the code changed nothing", v)
    if n_changed > MAX_CHANGED * in_scope.sum():
        return _skip(f"changed {n_changed} of {in_scope.sum()} rows in scope (too many)", v)
    if p.where and flagged:
        overlap = len(set(changed) & flagged) / n_changed
        if overlap < 0.5:
            return _skip(f"only {overlap:.0%} of the changed rows were flagged", v)

    result = RepairResult(
        action="GENERATED_REPAIR",
        changes=[
            f"{'skill ' + skill.id + ': ' if skill else 'generated repair: '}"
            f"{p.description or 'no description'} ({n_changed} {p.scope} rows, "
            f"{describe(p.where) if p.where else 'flagged rows'})"
        ],
        rows_changed=n_changed,
        skill=None if skill else p.model_dump(),
    )
    return v.child(ds=new_ds), result


def _apply_table(ds, v: Version, selected: np.ndarray, code: str) -> list:
    id_col = ds.id_column
    cols = [c for c in ds.items.columns if c != v.contract.modalities["image"].column]
    before = ds.items.loc[selected, cols].reset_index(drop=True)
    after = run_table(code, before.copy())
    if len(after) != len(before) or list(after[id_col]) != list(before[id_col]):
        raise ValueError("rows were added, removed or reordered")
    if set(after.columns) != set(before.columns):
        raise ValueError(f"columns changed: {sorted(set(after.columns) ^ set(before.columns))}")
    after = after[cols]
    for c in v.contract.tabular.numeric:
        if c in after.columns and not pd.api.types.is_numeric_dtype(after[c]):
            raise ValueError(f"numeric column {c!r} is no longer numeric")

    def norm(df):  # parquet round trips may change dtypes; compare values as text
        return df.astype(object).where(df.notna(), None).astype(str).to_numpy()

    changed_rows = (norm(before) != norm(after)).any(axis=1)
    for c in cols:
        ds.items.loc[selected, c] = after[c].to_numpy()
    return before.loc[changed_rows, id_col].tolist()


def _apply_image(ds, v: Version, selected: np.ndarray, code: str) -> list:
    col = v.contract.modalities["image"].column
    rows = ds.items.index[selected & ds.items[col].notna().to_numpy()]
    tag = hashlib.sha256(code.encode()).hexdigest()[:10]
    rel_dir = f"repairs/generated/{tag}"
    (ds.base_dir / rel_dir).mkdir(parents=True, exist_ok=True)
    jobs, new_paths = [], {}
    for i in rows:
        rel = f"{rel_dir}/{ds.items.at[i, ds.id_column]}.jpg"
        jobs.append((ds.base_dir / ds.items.at[i, col], ds.base_dir / rel))
        new_paths[i] = rel
    run_image(code, jobs)
    ds.items.loc[list(new_paths), col] = pd.Series(new_paths)
    return ds.items.loc[list(new_paths), ds.id_column].tolist()
