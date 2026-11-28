"""Shared feature preprocessing pipeline for training and inference."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_feature_columns(params: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return ordered numeric and categorical feature column names from params.yaml."""
    data_cfg = params["data"]
    return list(data_cfg["numeric_features"]), list(data_cfg["categorical_features"])


def build_preprocessor(params: dict[str, Any]) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer using only the 8 serving features."""
    numeric_cols, categorical_cols = get_feature_columns(params)

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
