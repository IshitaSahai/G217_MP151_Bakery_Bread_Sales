"""Programmatic detection of the seven data quality issues defined in STUDENT_HANDBOOK.md."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mp151.config import load_params, resolve_path

STANDARD_UNIT_FACTORS = (10, 12, 60, 100, 1000)
SENTINEL_CANDIDATES = (-9999, -999, -99, -1, 999, 9999, 99999)


def compute_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_leaking_column(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    target_col: str,
    corr_threshold: float = 0.95,
) -> dict[str, Any]:
    """Check whether any feature column leaks the target or is absent from holdout."""
    missing_in_holdout = sorted(
        col for col in train_df.columns if col != target_col and col not in holdout_df.columns
    )
    if missing_in_holdout:
        return {"present": True, "column": missing_in_holdout[0]}

    if target_col in train_df.columns:
        numeric_cols = [
            col
            for col in train_df.select_dtypes(include=[np.number]).columns
            if col != target_col
        ]
        for col in numeric_cols:
            corr = train_df[col].corr(train_df[target_col])
            if pd.notna(corr) and abs(float(corr)) >= corr_threshold:
                return {"present": True, "column": col}

    return {"present": False, "column": None}


def _snap_unit_factor(ratio: float) -> int:
    """Snap an empirical group ratio to the nearest standard unit conversion factor."""
    return min(STANDARD_UNIT_FACTORS, key=lambda candidate: abs(candidate - ratio))


def detect_unit_mixup(
    train_df: pd.DataFrame,
    group_col: str,
    numeric_cols: list[str],
    ratio_threshold: float = 5.0,
) -> dict[str, Any]:
    """Detect whether one group recorded a numeric column in a scaled unit."""
    for col in numeric_cols:
        medians = train_df.groupby(group_col)[col].median().dropna()
        if len(medians) < 2:
            continue
        positive_medians = medians[medians > 0]
        if len(positive_medians) < 2:
            continue

        max_group = str(positive_medians.idxmax())
        min_val = float(positive_medians.min())
        max_val = float(positive_medians.max())
        other_median = float(positive_medians.drop(labels=[max_group]).median())
        ratio = max_val / other_median if other_median > 0 else max_val / min_val
        if ratio >= ratio_threshold:
            return {
                "present": True,
                "column": col,
                "group_value": max_group,
                "factor": _snap_unit_factor(ratio),
            }

    return {"present": False, "column": None, "group_value": None, "factor": None}


def detect_sentinel_value(
    train_df: pd.DataFrame,
    numeric_cols: list[str],
    min_count: int = 5,
) -> dict[str, Any]:
    """Detect repeated sentinel numbers such as -1, -999, 999, or 9999."""
    best_match: dict[str, Any] | None = None
    for col in numeric_cols:
        counts = train_df[col].value_counts(dropna=True)
        for candidate in SENTINEL_CANDIDATES:
            if candidate in counts.index:
                cnt = int(counts.loc[candidate])
                if cnt >= min_count:
                    if best_match is None or cnt > best_match["count"]:
                        best_match = {
                            "present": True,
                            "column": col,
                            "value": int(candidate),
                            "count": cnt,
                        }
    if best_match is not None:
        return best_match
    return {"present": False, "column": None, "value": None, "count": None}


def detect_duplicate_rows(train_df: pd.DataFrame) -> dict[str, Any]:
    """Detect exact duplicate rows using df.duplicated().sum()."""
    dup_count = int(train_df.duplicated().sum())
    if dup_count > 0:
        return {"present": True, "count": dup_count}
    return {"present": False, "count": None}


def detect_stuck_sensor(
    train_df: pd.DataFrame,
    date_col: str,
    numeric_cols: list[str],
    min_run: int = 20,
    id_col: str | None = "record_id",
) -> dict[str, Any]:
    """Detect a long contiguous run of identical readings when sorted by date."""
    sort_cols = [date_col, id_col] if id_col and id_col in train_df.columns else [date_col]
    ordered = train_df.sort_values(sort_cols).reset_index(drop=True)

    longest: tuple[int, str, str, str] | None = None
    for col in numeric_cols:
        series = ordered[col]
        run_ids = (series != series.shift()).cumsum()
        grouped = ordered.groupby(run_ids, sort=False).agg(
            run_len=(col, "size"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
            val=(col, "first"),
        )
        valid_runs = grouped[grouped["val"].notna() & (grouped["run_len"] >= min_run)]
        if not valid_runs.empty:
            top = valid_runs.sort_values("run_len", ascending=False).iloc[0]
            run_len = int(top["run_len"])
            if longest is None or run_len > longest[0]:
                longest = (
                    run_len,
                    col,
                    str(top["start_date"]),
                    str(top["end_date"]),
                )

    if longest is not None:
        return {
            "present": True,
            "column": longest[1],
            "start_date": longest[2],
            "end_date": longest[3],
        }
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def detect_target_typos(
    train_df: pd.DataFrame,
    target_col: str,
    factor: int = 10,
    gap_ratio: float = 2.0,
) -> dict[str, Any]:
    """Detect target values typed with an extra trailing zero separated by a clear gap."""
    if target_col not in train_df.columns or train_df[target_col].dropna().empty:
        return {"present": False, "count": None}

    values = np.sort(train_df[target_col].dropna().to_numpy(dtype=float))
    if len(values) < 10:
        return {"present": False, "count": None}

    q95 = float(np.quantile(values, 0.95))
    median_val = float(np.median(values))
    for idx in range(len(values) - 1, 0, -1):
        low = values[idx - 1]
        high = values[idx]
        if low > 0 and (high / low) >= gap_ratio and high >= max(q95, median_val * (factor / 4.0)):
            tail = values[idx:]
            if len(tail) <= max(1, int(0.05 * len(values))) and np.all(tail % factor == 0):
                return {"present": True, "count": int(len(tail))}

    return {"present": False, "count": None}


def detect_spelling_variants(
    train_df: pd.DataFrame,
    categorical_cols: list[str],
    day_type_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Detect categorical columns with casing, whitespace, or abbreviation variants."""
    aliases = {k.lower().strip(): v.lower().strip() for k, v in (day_type_aliases or {}).items()}
    for col in categorical_cols:
        raw_values = train_df[col].dropna().astype(str)
        raw_unique = set(raw_values.unique())
        normalized = raw_values.str.strip().str.lower().replace(aliases)
        clean_unique = set(normalized.unique())
        if len(raw_unique) > len(clean_unique):
            return {
                "present": True,
                "column": col,
                "true_levels": int(len(clean_unique)),
            }

    return {"present": False, "column": None, "true_levels": None}


def inspect_all_data_issues(
    train_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    params: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Run all seven data-quality checks and return results in findings.yaml format."""
    data_cfg = params["data"]
    clean_cfg = params["cleaning"]
    numeric_cols = list(data_cfg["numeric_features"])
    categorical_cols = list(data_cfg["categorical_features"])

    return {
        "leaking_column": detect_leaking_column(
            train_df, holdout_df, target_col=data_cfg["target_column"]
        ),
        "unit_mixup": detect_unit_mixup(
            train_df, group_col=data_cfg["group_column"], numeric_cols=numeric_cols
        ),
        "sentinel_value": detect_sentinel_value(train_df, numeric_cols=numeric_cols),
        "duplicate_rows": detect_duplicate_rows(train_df),
        "stuck_sensor": detect_stuck_sensor(
            train_df,
            date_col=data_cfg["date_column"],
            numeric_cols=numeric_cols,
            min_run=int(clean_cfg["stuck_sensor_min_run"]),
            id_col=data_cfg["id_column"],
        ),
        "target_typos": detect_target_typos(
            train_df,
            target_col=data_cfg["target_column"],
            factor=int(clean_cfg["target_typo_factor"]),
        ),
        "spelling_variants": detect_spelling_variants(
            train_df,
            categorical_cols=categorical_cols,
            day_type_aliases=clean_cfg.get("day_type_aliases"),
        ),
    }


def main() -> None:
    """CLI entry point to inspect raw datasets and print all seven findings."""
    params = load_params()
    train_path = resolve_path(params["paths"]["raw_train"])
    later_path = resolve_path(params["paths"]["raw_later"])
    holdout_path = resolve_path(params["paths"]["raw_holdout"])

    for label, path in [("train", train_path), ("later", later_path), ("holdout", holdout_path)]:
        if path.exists():
            print(f"{label}_sha256: {compute_file_sha256(path)}")

    train_df = pd.read_csv(train_path)
    holdout_df = pd.read_csv(holdout_path)
    issues = inspect_all_data_issues(train_df, holdout_df, params)
    for name, detail in issues.items():
        print(f"{name}: {detail}")


if __name__ == "__main__":
    main()
