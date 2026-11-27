"""Tabular encoding, fitted on the train split only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING = "__missing__"


class TabularEncoder:
    def __init__(self, categorical: list[str], numeric: list[str]) -> None:
        self.categorical = categorical
        self.numeric = numeric
        transformers = []
        if categorical:
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                    categorical,
                )
            )
        if numeric:
            transformers.append(
                ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
            )
        self._ct = ColumnTransformer(transformers)

    def _prep(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[self.categorical + self.numeric].copy()
        for c in self.categorical:
            out[c] = out[c].astype("object").where(out[c].notna(), MISSING).astype(str)
        for c in self.numeric:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
        return out

    def fit(self, train_df: pd.DataFrame) -> TabularEncoder:
        self._ct.fit(self._prep(train_df))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self._ct.transform(self._prep(df)), dtype=np.float32)

    def feature_names(self) -> list[str]:
        return list(self._ct.get_feature_names_out())
