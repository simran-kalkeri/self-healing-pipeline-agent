"""Profile an uploaded table and propose a contract. The user confirms before anything runs."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

MIN_CLASS_ROWS = 20  # 60/20/20 split, and five folds inside train
MAX_CLASSES = 100
TARGET_NAMES = ("label", "target", "class", "category", "y", "outcome", "articletype")
IMAGE_VALUE = re.compile(r"\.(?:jpe?g|png|webp|bmp)$", re.I)


class Proposal(BaseModel):
    """What the service thinks the upload is. Every field can be changed by the user."""

    target: str | None = None
    task: str = "multiclass"
    id_column: str | None = None  # None: rows are numbered
    image_column: str | None = None
    text_column: str | None = None
    time_column: str | None = None  # set to split by time instead of at random
    categorical: list[str] = Field(default_factory=list)
    numeric: list[str] = Field(default_factory=list)
    excluded: dict[str, str] = Field(default_factory=dict)  # column -> why


def _is_text(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def _row_counter(s: pd.Series) -> bool:
    """Whole numbers that count the rows (1, 2, 3 …), whatever the column is called."""
    if not pd.api.types.is_integer_dtype(s) or len(s) < 20 or not s.is_unique:
        return False
    return int(s.max()) - int(s.min()) + 1 == len(s)


def _parses_as_time(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    x = s.dropna().astype(str).head(200)
    if not _is_text(s) or x.empty or not x.str.contains(r"\d{1,4}[-/:]\d{1,2}").mean() > 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bool(pd.to_datetime(x, errors="coerce", format="mixed").notna().mean() > 0.9)


def names_label(x: pd.Series, y: pd.Series) -> bool:
    """Does the value of *x* give away *y*? (A parent category, or the label re-coded.)

    Only values that repeat count, so an id-like column is not blamed."""
    d = pd.DataFrame({"x": x.astype(str), "y": y.astype(str)})[x.notna() & y.notna()]
    n = d["x"].map(d["x"].value_counts())
    d = d[n >= 5]
    if len(d) < 0.5 * max(len(x), 1) or d["y"].nunique() < 2 or d["x"].nunique() < 2:
        return False
    purity = d.groupby("x")["y"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(d)
    base = d["y"].value_counts(normalize=True).iloc[0]
    return purity > 0.99 and base < 0.95


def guess_target(df: pd.DataFrame) -> str | None:
    by_name = [c for c in df.columns if c.lower().replace("_", "") in TARGET_NAMES]
    if by_name:
        return by_name[0]
    last = df.columns[-1]
    return last if 2 <= df[last].nunique() <= MAX_CLASSES else None


def propose(df: pd.DataFrame, target: str | None = None, has_images: bool = False) -> Proposal:
    p = Proposal(target=target if target in df.columns else guess_target(df))
    y = df[p.target] if p.target else None
    if y is not None and y.nunique() == 2:
        p.task = "binary"
    n = len(df)
    free_text = {}
    for c in df.columns:
        if c == p.target:
            continue
        s, nun = df[c], df[c].nunique()
        if s.isna().all() or nun <= 1:
            p.excluded[c] = "constant or empty"
        elif _parses_as_time(s):
            p.excluded[c] = "date or time (choose it as time_column to split by time)"
        elif has_images and _is_text(s) and s.dropna().astype(str).str.contains(
            IMAGE_VALUE
        ).mean() > 0.8:  # fmt: skip
            if p.image_column is None:
                p.image_column = c
            else:
                p.excluded[c] = "a second image column"
        elif re.fullmatch(r"(.*_)?(id|uuid|guid|key|index)", c.lower()) or c == "Unnamed: 0":
            if nun == n and p.id_column is None and c != "Unnamed: 0":
                p.id_column = c
            else:
                p.excluded[c] = "an identifier"
        elif _row_counter(s):
            p.excluded[c] = "a row number: the order of the rows can give the label away"
        elif y is not None and names_label(s, y):
            p.excluded[c] = "its value gives the label away (leakage)"
        elif pd.api.types.is_bool_dtype(s):
            p.categorical.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            p.numeric.append(c)
        elif pd.to_numeric(s, errors="coerce").notna().sum() > 0.9 * s.notna().sum() and nun > 20:
            p.numeric.append(c)  # numbers stored as text: the schema repair casts them
        elif s.dropna().astype(str).str.split().map(len).mean() >= 3 and nun > 0.3 * n:
            free_text[c] = s.dropna().astype(str).str.len().mean()
        elif nun <= max(50, 0.05 * n):
            p.categorical.append(c)
        else:
            p.excluded[c] = f"{nun} different values: an identifier or personal data?"
    if free_text:
        p.text_column = max(free_text, key=free_text.get)
        p.excluded |= {c: "a second text column" for c in free_text if c != p.text_column}
    return p


def profile(df: pd.DataFrame) -> list[dict]:
    """A short per-column summary for the confirmation screen."""
    out = []
    for c in df.columns:
        s = df[c]
        row = {"column": c, "dtype": str(s.dtype), "null": round(float(s.isna().mean()), 4),
               "unique": int(s.nunique())}  # fmt: skip
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            x = s.dropna().astype(float)
            x = x[np.isfinite(x)]
            if len(x):
                row["range"] = [float(x.min()), float(x.median()), float(x.max())]
        else:
            top = s.dropna().astype(str).value_counts().head(5)
            row["top"] = {k[:60]: int(v) for k, v in top.items()}
        out.append(row)
    return out
