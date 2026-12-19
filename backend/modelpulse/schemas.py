"""Pydantic schemas for ModelPulse REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal[
    "text_classification",
    "tabular_classification",
    "tabular_regression",
    "json_extraction",
]


class HealthIssue(BaseModel):
    code: str
    severity: Literal["info", "warning", "critical"]
    title: str
    detail: str
    recommendation: str
    affected_rows: int = 0


class ColumnProfile(BaseModel):
    name: str
    inferred_type: Literal["text", "numeric", "categorical", "boolean"]
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[str] = Field(default_factory=list)


class DataHealthReport(BaseModel):
    score: int
    grade: Literal["ready", "needs_attention", "at_risk"]
    row_count: int
    column_count: int
    duplicate_rows: int
    conflicting_label_rows: int
    leakage_risk_rows: int
    class_imbalance_ratio: float | None = None
    underrepresented_classes: list[str] = Field(default_factory=list)
    suggested_target: str | None = None
    suggested_task: TaskType | None = None
    needs_labeling: bool = False
    columns: list[ColumnProfile] = Field(default_factory=list)
    issues: list[HealthIssue] = Field(default_factory=list)


class DatasetSummary(BaseModel):
    id: str
    name: str
    filename: str
    file_format: str
    row_count: int
    columns: list[str]
    target_column: str | None = None
    task_type: str | None = None
    health_score: int
    is_cleaned: bool
    created_at: str


class DatasetDetail(DatasetSummary):
    health: DataHealthReport
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)


class AutoLabelRequest(BaseModel):
    text_column: str
    candidate_labels: list[str] = Field(default_factory=list)
    mode: Literal["cpu", "llm"] = "cpu"
    n_clusters: int = 4
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None


class SaveLabelsRequest(BaseModel):
    target_column: str = "label"
    labels: dict[int, str]


class EnterpriseSettingsRequest(BaseModel):
    pii_redaction_enabled: bool | None = None
    drift_webhook_url: str | None = None


class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    model_name: str | None = None
    task_type: Literal[
        "auto",
        "text_classification",
        "tabular_classification",
        "tabular_regression",
        "json_extraction",
    ] = "auto"


class CandidateResult(BaseModel):
    name: str
    family: str
    is_baseline: bool = False
    primary_metric_name: str
    primary_metric: float
    secondary_metric_name: str
    secondary_metric: float
    train_metric: float
    overfit_gap: float
    avg_latency_ms: float
    selected: bool = False


class ErrorExample(BaseModel):
    row_index: int
    input_preview: str
    true_label: str
    predicted_label: str
    confidence: float


class ModelDetail(BaseModel):
    id: str
    dataset_id: str
    name: str
    version: int
    task_type: str
    target_column: str
    feature_columns: list[str]
    active: bool
    best_candidate: str
    baseline_metrics: dict[str, Any]
    best_metrics: dict[str, Any]
    candidates: list[CandidateResult]
    verdict_level: Literal["ship", "caution", "block"]
    verdict_title: str
    verdict_summary: str
    warnings: list[str]
    error_gallery: list[ErrorExample]
    eval_class_dist: dict[str, float]
    eval_avg_confidence: float
    train_rows: int
    eval_rows: int
    corrections_used: int
    parent_model_id: str | None = None
    created_at: str


class PredictRequest(BaseModel):
    input: dict[str, Any] | str


class PredictResponse(BaseModel):
    event_id: str
    model_id: str
    model_version: int
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    estimated_cost_usd: float
    frontier_baseline_cost_usd: float
    created_at: str


class FeedbackRequest(BaseModel):
    status: Literal["correct", "corrected"]
    corrected_label: str | None = None


class TelemetryEventItem(BaseModel):
    id: str
    model_id: str
    model_version: int
    input_preview: str
    input_data: dict[str, Any]
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    estimated_cost_usd: float
    frontier_baseline_cost_usd: float
    feedback_status: Literal["none", "correct", "corrected"]
    corrected_label: str | None = None
    created_at: str


class TelemetryBucket(BaseModel):
    bucket: str
    count: int
    avg_confidence: float
    avg_latency_ms: float


class TelemetrySummary(BaseModel):
    model_id: str
    model_version: int
    total_requests: int
    p50_latency_ms: float
    p95_latency_ms: float
    avg_live_confidence: float
    eval_avg_confidence: float
    confidence_delta: float
    distribution_shift: float
    eval_distribution: dict[str, float]
    live_distribution: dict[str, float]
    verified_count: int
    corrected_count: int
    human_verified_accuracy: float | None = None
    total_cost_usd: float
    frontier_cost_usd: float
    estimated_cost_saved_usd: float
    drift_status: Literal["healthy", "watch", "retrain_recommended"]
    drift_reason: str
    pending_corrections: int
    timeseries: list[TelemetryBucket]
    recent_events: list[TelemetryEventItem]


class RetrainResponse(BaseModel):
    new_model: ModelDetail
    previous_model: ModelDetail
    metric_delta: float
    metric_name: str
    improved: bool
    summary: str
