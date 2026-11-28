"""Reproducible data cleaning utilities for MP151 Bakery Bread Sales."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mp151.config import load_params, resolve_path
from mp151.data_quality import detect_stuck_sensor


def normalize_day_type(
    series: pd.Series,
    aliases: dict[str, str] | None = None,
) -> pd.Series:
    """Standardize casing, whitespace, and shorthand variants in day_type."""
    mapping = {k.strip().lower(): v.strip().lower() for k, v in (aliases or {}).items()}
    cleaned = series.astype(str).str.strip().str.lower()
    return cleaned.replace(mapping)


def clean_bakery_dataframe(
    df: pd.DataFrame,
    params: dict[str, Any],
    is_training: bool = True,
) -> pd.DataFrame:
    """Apply deterministic, leak-free cleaning rules configured in params.yaml.

    Original raw CSV files are never modified; a cleaned copy is returned.
    """
    cleaned = df.copy()
    data_cfg = params["data"]
    clean_cfg = params["cleaning"]

    # 1. Remove exact duplicate rows if any exist.
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # 2. Normalize categorical spelling variants.
    if "day_type" in cleaned.columns:
        cleaned["day_type"] = normalize_day_type(
            cleaned["day_type"],
            aliases=clean_cfg.get("day_type_aliases"),
        )
    group_col = data_cfg["group_column"]
    if group_col in cleaned.columns:
        cleaned[group_col] = cleaned[group_col].astype(str).str.strip()

    # 3. Fix unit mixup (Mall Road price_rs recorded in paise instead of rupees).
    unit_col = clean_cfg["unit_mixup_column"]
    unit_outlet = clean_cfg["unit_mixup_outlet"]
    unit_factor = float(clean_cfg["unit_mixup_factor"])
    if unit_col in cleaned.columns and group_col in cleaned.columns:
        mask_unit = (cleaned[group_col] == unit_outlet) & (cleaned[unit_col] > 500.0)
        if mask_unit.any():
            cleaned[unit_col] = cleaned[unit_col].astype(float)
        cleaned.loc[mask_unit, unit_col] = cleaned.loc[mask_unit, unit_col] / unit_factor

    # 4. Replace sentinel readings with NaN so the ML pipeline imputes them cleanly.
    sentinel_col = clean_cfg["sentinel_column"]
    sentinel_val = clean_cfg["sentinel_value"]
    if sentinel_col in cleaned.columns:
        cleaned[sentinel_col] = pd.to_numeric(cleaned[sentinel_col], errors="coerce")
        cleaned.loc[cleaned[sentinel_col] == sentinel_val, sentinel_col] = np.nan

    # 5. Mask stuck sensor intervals in historical data with NaN for imputation.
    if is_training and data_cfg["date_column"] in cleaned.columns:
        stuck_col = clean_cfg["stuck_sensor_column"]
        stuck_info = detect_stuck_sensor(
            cleaned,
            date_col=data_cfg["date_column"],
            numeric_cols=[stuck_col],
            min_run=int(clean_cfg["stuck_sensor_min_run"]),
            id_col=data_cfg["id_column"],
        )
        if stuck_info["present"] and stuck_info["column"] == stuck_col:
            date_series = cleaned[data_cfg["date_column"]].astype(str)
            stuck_mask = (date_series >= stuck_info["start_date"]) & (
                date_series <= stuck_info["end_date"]
            )
            cleaned[stuck_col] = cleaned[stuck_col].astype(float)
            cleaned.loc[stuck_mask, stuck_col] = np.nan

    # 6. Correct 10x target entry typos in training data.
    target_col = data_cfg["target_column"]
    if is_training and target_col in cleaned.columns:
        typo_threshold = float(clean_cfg["target_typo_threshold"])
        typo_factor = float(clean_cfg["target_typo_factor"])
        typo_mask = cleaned[target_col] > typo_threshold
        if typo_mask.any():
            cleaned[target_col] = cleaned[target_col].astype(float)
        cleaned.loc[typo_mask, target_col] = cleaned.loc[typo_mask, target_col] / typo_factor

    return cleaned


def run_cleaning_pipeline(params_path: Path | str | None = None) -> tuple[Path, Path]:
    """Clean raw train.csv and later.csv into data/processed/ without modifying raw files."""
    params = load_params(params_path)
    raw_train = resolve_path(params["paths"]["raw_train"])
    raw_later = resolve_path(params["paths"]["raw_later"])
    clean_train_out = resolve_path(params["paths"]["clean_train"])
    clean_later_out = resolve_path(params["paths"]["clean_later"])

    clean_train_out.parent.mkdir(parents=True, exist_ok=True)
    clean_later_out.parent.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(raw_train)
    later_df = pd.read_csv(raw_later)

    train_clean = clean_bakery_dataframe(train_df, params, is_training=True)
    later_clean = clean_bakery_dataframe(later_df, params, is_training=False)

    train_clean.to_csv(clean_train_out, index=False)
    later_clean.to_csv(clean_later_out, index=False)
    return clean_train_out, clean_later_out


if __name__ == "__main__":
    train_out, later_out = run_cleaning_pipeline()
    print(f"Saved cleaned datasets to {train_out} and {later_out}")
