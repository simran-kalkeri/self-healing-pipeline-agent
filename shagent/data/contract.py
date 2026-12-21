"""Dataset contract: what a valid dataset looks like, and a validator for it."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import yaml
from pydantic import BaseModel, Field


class TargetSpec(BaseModel):
    column: str
    task: Literal["binary", "multiclass"] = "multiclass"
    top_k_classes: int | None = None


class ModalitySpec(BaseModel):
    column: str


class TabularSpec(BaseModel):
    categorical: list[str] = Field(default_factory=list)
    numeric: list[str] = Field(default_factory=list)

    @property
    def columns(self) -> list[str]:
        return [*self.categorical, *self.numeric]


class TextMasking(BaseModel):
    """Remove words that name the label from the text before any model sees it.

    Product titles usually end with the category ("Puma Men Black Casual Shoes"),
    which turns the task into string matching. Masking forces the model to use
    the image, the rest of the title (brand, colour, style) and the tabular columns.
    """

    terms_from_columns: list[str] = Field(default_factory=list)
    extra_terms: list[str] = Field(default_factory=list)
    keep_original_as: str | None = "text_raw"


class ExcludedColumn(BaseModel):
    column: str
    reason: str


class Contract(BaseModel):
    name: str
    id_column: str
    target: TargetSpec
    modalities: dict[Literal["image", "text"], ModalitySpec]
    tabular: TabularSpec
    text_masking: TextMasking | None = None
    excluded_columns: list[ExcludedColumn] = Field(default_factory=list)
    max_null_fraction: dict[str, float] = Field(default_factory=lambda: {"default": 0.05})

    @property
    def feature_columns(self) -> list[str]:
        """Columns models may read (never includes target or excluded columns)."""
        cols = [m.column for m in self.modalities.values()] + self.tabular.columns
        excluded = {e.column for e in self.excluded_columns} | {self.target.column}
        return [c for c in cols if c not in excluded]

    @property
    def required_columns(self) -> list[str]:
        return [self.id_column, self.target.column, *self.feature_columns]

    def absent(self, modality: str) -> bool:
        """True for a modality the dataset never had (its column is a null placeholder)."""
        spec = self.modalities.get(modality)
        return spec is None or self.null_limit(spec.column) >= 1.0

    def null_limit(self, column: str) -> float:
        return self.max_null_fraction.get(column, self.max_null_fraction.get("default", 0.05))


class Violation(BaseModel):
    column: str
    check: Literal["missing_column", "dtype", "null_fraction", "duplicate_id", "unknown_class"]
    detail: str


def load_contract(path: str | Path) -> Contract:
    with open(path, encoding="utf-8") as f:
        return Contract.model_validate(yaml.safe_load(f))


def validate(
    df: pd.DataFrame, contract: Contract, classes: list[str] | None = None
) -> list[Violation]:
    """Return every contract violation found in *df* (empty list = valid)."""
    violations: list[Violation] = []

    for col in contract.required_columns:
        if col not in df.columns:
            violations.append(Violation(column=col, check="missing_column", detail="not present"))
    present = [c for c in contract.required_columns if c in df.columns]

    for col in contract.tabular.numeric:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            detail = f"expected numeric, got {df[col].dtype}"
            violations.append(Violation(column=col, check="dtype", detail=detail))

    text_col = contract.modalities.get("text")
    if text_col and text_col.column in df.columns:
        col = text_col.column
        non_null = df[col].dropna()
        if not non_null.map(lambda v: isinstance(v, str)).all():
            violations.append(Violation(column=col, check="dtype", detail="expected strings"))

    for col in present:
        frac = float(df[col].isna().mean())
        limit = contract.null_limit(col)
        if frac > limit:
            violations.append(
                Violation(
                    column=col, check="null_fraction", detail=f"{frac:.1%} null > limit {limit:.1%}"
                )
            )

    if contract.id_column in df.columns and df[contract.id_column].duplicated().any():
        n = int(df[contract.id_column].duplicated().sum())
        violations.append(
            Violation(column=contract.id_column, check="duplicate_id", detail=f"{n} duplicates")
        )

    if classes is not None and contract.target.column in df.columns:
        unknown = set(df[contract.target.column].dropna().unique()) - set(classes)
        if unknown:
            violations.append(
                Violation(
                    column=contract.target.column,
                    check="unknown_class",
                    detail=f"{len(unknown)} unknown: {sorted(map(str, unknown))[:5]}",
                )
            )

    return violations
