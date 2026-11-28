"""Configuration loader for MP151 project settings from params.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params(params_path: Path | str | None = None) -> dict[str, Any]:
    """Load project configuration from params.yaml using yaml.safe_load."""
    path = Path(params_path) if params_path is not None else DEFAULT_PARAMS_PATH
    with path.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    if not isinstance(params, dict):
        raise ValueError(f"Expected mapping in {path}, got {type(params).__name__}")
    return params


def resolve_path(relative_or_abs: str | Path, root: Path | None = None) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    base = root if root is not None else PROJECT_ROOT
    candidate = Path(relative_or_abs)
    return candidate if candidate.is_absolute() else (base / candidate)
