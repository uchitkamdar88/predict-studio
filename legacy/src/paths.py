"""
src/paths.py
============
Centralized, CWD-independent path resolution for data, models, and assets.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def resolve_project_path(path_or_env: str | Path, default_relative: str) -> Path:
    """
    Resolve a configured path relative to the project root when needed.

    If ``path_or_env`` is absolute or exists relative to the current working
    directory, it is returned as-is; otherwise it is resolved relative to
    ``PROJECT_ROOT``.
    """
    candidate = Path(path_or_env) if path_or_env else Path(default_relative)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return PROJECT_ROOT / candidate


def get_default_data_path() -> Path:
    """Return the resolved path to the historical BMW sales CSV dataset."""
    env_val = os.environ.get("BMW_DATA_PATH", "data/bmw_sales_data.csv")
    return resolve_project_path(env_val, "data/bmw_sales_data.csv")


def get_default_models_dir() -> Path:
    """Return the resolved path to the trained model artifacts directory."""
    env_val = os.environ.get("BMW_MODELS_DIR", "models")
    return resolve_project_path(env_val, "models")


def get_assets_dir() -> Path:
    """Return the resolved path to the static UI assets directory."""
    return PROJECT_ROOT / "assets"
