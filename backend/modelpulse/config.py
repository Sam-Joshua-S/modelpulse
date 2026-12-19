"""Runtime configuration for ModelPulse."""

from __future__ import annotations

import os
from pathlib import Path


def get_data_dir() -> Path:
    raw = os.environ.get("MODELPULSE_DATA_DIR")
    base = Path(raw) if raw else Path(__file__).resolve().parent.parent / "data"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_db_path() -> Path:
    return get_data_dir() / "modelpulse.db"


def get_datasets_dir() -> Path:
    d = get_data_dir() / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_artifacts_dir() -> Path:
    d = get_data_dir() / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d
