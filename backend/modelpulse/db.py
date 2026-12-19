"""SQLite persistence layer for ModelPulse."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from modelpulse.config import get_db_path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_format TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    target_column TEXT,
    task_type TEXT,
    health_score INTEGER NOT NULL,
    health_json TEXT NOT NULL,
    data_path TEXT NOT NULL,
    eval_indices_json TEXT,
    is_cleaned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    name TEXT NOT NULL,
    version INTEGER NOT NULL,
    task_type TEXT NOT NULL,
    target_column TEXT NOT NULL,
    feature_columns_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    best_candidate TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    baseline_metrics_json TEXT NOT NULL,
    best_metrics_json TEXT NOT NULL,
    candidates_json TEXT NOT NULL,
    verdict_level TEXT NOT NULL,
    verdict_title TEXT NOT NULL,
    verdict_summary TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    error_gallery_json TEXT NOT NULL,
    eval_class_dist_json TEXT NOT NULL,
    eval_avg_confidence REAL NOT NULL,
    train_rows INTEGER NOT NULL,
    eval_rows INTEGER NOT NULL,
    corrections_used INTEGER NOT NULL DEFAULT 0,
    parent_model_id TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets(id)
);

CREATE TABLE IF NOT EXISTS telemetry_events (
    id TEXT PRIMARY KEY,
    model_id TEXT NOT NULL,
    model_version INTEGER NOT NULL,
    input_preview TEXT NOT NULL,
    input_json TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    frontier_baseline_cost_usd REAL NOT NULL,
    feedback_status TEXT NOT NULL DEFAULT 'none',
    corrected_label TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (model_id) REFERENCES models(id)
);

CREATE INDEX IF NOT EXISTS idx_models_dataset ON models(dataset_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_model ON telemetry_events(model_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_created ON telemetry_events(created_at);
"""


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(SCHEMA_SQL)


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return default
    return json.loads(raw)
