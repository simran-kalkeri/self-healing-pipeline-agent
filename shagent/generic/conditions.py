"""A tiny condition language over the view, shared by hypothesis tests and generated
repairs: ``{"column": "season", "op": "==", "value": "Winter"}``, or a list of such
conditions (all must hold)."""

from __future__ import annotations

import numpy as np
import pandas as pd

OPS = {
    "==": lambda s, v: s.astype(str) == str(v),
    "!=": lambda s, v: s.astype(str) != str(v),
    "<": lambda s, v: pd.to_numeric(s, errors="coerce") < float(v),
    "<=": lambda s, v: pd.to_numeric(s, errors="coerce") <= float(v),
    ">": lambda s, v: pd.to_numeric(s, errors="coerce") > float(v),
    ">=": lambda s, v: pd.to_numeric(s, errors="coerce") >= float(v),
    "in": lambda s, v: s.astype(str).isin([str(x) for x in v]),
    "not in": lambda s, v: ~s.astype(str).isin([str(x) for x in v]),
    "isnull": lambda s, v: s.isna() | (s.astype(str) == "__null__"),
    "notnull": lambda s, v: ~(s.isna() | (s.astype(str) == "__null__")),
}
ALIASES = {"=": "==", "eq": "==", "ne": "!=", "not_in": "not in", "nin": "not in",
           "is null": "isnull", "is_null": "isnull", "not null": "notnull"}  # fmt: skip


def mask(view: pd.DataFrame, where) -> np.ndarray:
    if not where:
        return np.ones(len(view), dtype=bool)
    conds = where if isinstance(where, list) else [where]
    out = np.ones(len(view), dtype=bool)
    for c in conds:
        col, op = c["column"], c.get("op", "==")
        op = ALIASES.get(str(op).lower(), op)
        if op in ("in", "not in") and not isinstance(c.get("value"), list | tuple):
            c = {**c, "value": [c.get("value")]}
        if col == "id":
            out &= view.index.astype(str).isin([str(x) for x in np.atleast_1d(c["value"])])
            continue
        if col not in view.columns:
            raise KeyError(f"unknown column {col!r}")
        if op not in OPS:
            raise ValueError(f"unknown op {op!r}")
        out &= OPS[op](view[col], c.get("value")).fillna(False).to_numpy(dtype=bool)
    return out


def describe(where) -> str:
    if not where:
        return "all rows"
    conds = where if isinstance(where, list) else [where]
    return " and ".join(
        f"{c['column']} {c.get('op', '==')} {c.get('value', '')}".strip() for c in conds
    )
