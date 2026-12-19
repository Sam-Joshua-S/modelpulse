"""FastAPI REST API for ModelPulse."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse, Response

from modelpulse.adapters import build_finetune_bundle_zip
from modelpulse.config import get_datasets_dir
from modelpulse.db import dumps, get_conn, init_db, loads
from modelpulse.enterprise import (
    get_enterprise_settings,
    render_prometheus_metrics,
    update_enterprise_settings,
    verify_api_key,
)
from modelpulse.health import analyze_health, clean_dataframe
from modelpulse.ingestion import UnsupportedFormatError, extract_inference_inputs, registry
from modelpulse.labeling import bootstrap_labels_for_dataset, save_reviewed_labels
from modelpulse.samples import SAMPLE_REGISTRY
from modelpulse.schemas import (
    AutoLabelRequest,
    DataHealthReport,
    DatasetDetail,
    DatasetSummary,
    EnterpriseSettingsRequest,
    FeedbackRequest,
    ModelDetail,
    PredictRequest,
    PredictResponse,
    RetrainResponse,
    SaveLabelsRequest,
    TelemetryEventItem,
    TelemetrySummary,
    TrainRequest,
)
from modelpulse.telemetry import (
    activate_model,
    compute_telemetry_summary,
    render_html_report,
    retrain_with_corrections,
    run_prediction,
    submit_feedback,
)
from modelpulse.trainer import row_to_model_detail, train_model_for_dataset


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="ModelPulse API",
    version="0.2.0",
    description="Any-File Model Studio with Auto-Labeling, OpenAI Migration, JSON Extraction & Telemetry",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Protected router: open locally when MODELPULSE_API_KEY is unset, enforced when set
api_router = APIRouter(prefix="/api", dependencies=[Depends(verify_api_key)])


def _df_preview(df: pd.DataFrame, limit: int = 8) -> list[dict[str, Any]]:
    rows = df.head(limit).to_dict(orient="records")
    return [
        {str(k): (None if pd.isna(v) else v) for k, v in r.items()}
        for r in rows
    ]


def _store_dataset(
    df: pd.DataFrame,
    name: str,
    filename: str,
    file_format: str,
    target_column: str | None = None,
) -> DatasetDetail:
    dataset_id = f"ds_{uuid.uuid4().hex[:10]}"
    data_path = get_datasets_dir() / f"{dataset_id}.csv"
    df.to_csv(data_path, index=False)

    health = analyze_health(df, target_column=target_column)
    resolved_target = target_column or health.suggested_target
    now = datetime.now(UTC).isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                id, name, filename, file_format, row_count, columns_json,
                target_column, task_type, health_score, health_json,
                data_path, eval_indices_json, is_cleaned, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?, ?)
            """,
            (
                dataset_id,
                name,
                filename,
                file_format,
                len(df),
                dumps([str(c) for c in df.columns]),
                resolved_target,
                health.suggested_task,
                health.score,
                health.model_dump_json(),
                str(data_path),
                now,
                now,
            ),
        )

    return DatasetDetail(
        id=dataset_id,
        name=name,
        filename=filename,
        file_format=file_format,
        row_count=len(df),
        columns=[str(c) for c in df.columns],
        target_column=resolved_target,
        task_type=health.suggested_task,
        health_score=health.score,
        is_cleaned=False,
        created_at=now,
        health=health,
        preview_rows=_df_preview(df),
    )


def _row_to_dataset_summary(row: Any) -> DatasetSummary:
    return DatasetSummary(
        id=row["id"],
        name=row["name"],
        filename=row["filename"],
        file_format=row["file_format"],
        row_count=int(row["row_count"]),
        columns=loads(row["columns_json"], []),
        target_column=row["target_column"],
        task_type=row["task_type"],
        health_score=int(row["health_score"]),
        is_cleaned=bool(row["is_cleaned"]),
        created_at=row["created_at"],
    )


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "modelpulse", "version": "0.2.0"}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> PlainTextResponse:
    return PlainTextResponse(
        content=render_prometheus_metrics(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@api_router.get("/formats")
def list_formats() -> dict[str, list[str]]:
    return {"formats": registry.supported_formats()}


@api_router.get("/samples")
def list_samples() -> list[dict[str, Any]]:
    return [
        {
            "id": sid,
            "name": meta["name"],
            "description": meta["description"],
            "target_column": meta["target_column"],
            "task_type": meta["task_type"],
        }
        for sid, meta in SAMPLE_REGISTRY.items()
    ]


@api_router.get("/settings/enterprise")
def get_settings_endpoint() -> dict[str, Any]:
    s = get_enterprise_settings()
    return {
        "pii_redaction_enabled": s.pii_redaction_enabled,
        "drift_webhook_url": s.drift_webhook_url,
    }


@api_router.post("/settings/enterprise")
def update_settings_endpoint(req: EnterpriseSettingsRequest) -> dict[str, Any]:
    s = update_enterprise_settings(
        pii_redaction_enabled=req.pii_redaction_enabled,
        drift_webhook_url=req.drift_webhook_url,
    )
    return {
        "pii_redaction_enabled": s.pii_redaction_enabled,
        "drift_webhook_url": s.drift_webhook_url,
    }


@api_router.post("/datasets/sample/{sample_id}", response_model=DatasetDetail)
def load_sample_dataset(sample_id: str) -> DatasetDetail:
    if sample_id not in SAMPLE_REGISTRY:
        raise HTTPException(status_code=404, detail=f"Unknown sample '{sample_id}'.")
    meta = SAMPLE_REGISTRY[sample_id]
    df = meta["builder"]()
    fmt = Path(meta["filename"]).suffix.lstrip(".") or "csv"
    return _store_dataset(
        df=df,
        name=meta["name"],
        filename=meta["filename"],
        file_format=fmt,
        target_column=meta["target_column"],
    )


@api_router.post("/datasets/upload", response_model=DatasetDetail)
async def upload_dataset(file: UploadFile = File(...)) -> DatasetDetail:
    filename = file.filename or "upload.csv"
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        df, fmt = registry.parse(raw, filename)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse '{filename}': {exc}") from exc

    clean_name = Path(filename).stem.replace("_", " ").replace("-", " ").title()
    return _store_dataset(df=df, name=clean_name, filename=filename, file_format=fmt)


@api_router.get("/datasets", response_model=list[DatasetSummary])
def list_datasets() -> list[DatasetSummary]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
    return [_row_to_dataset_summary(r) for r in rows]


@api_router.get("/datasets/{dataset_id}", response_model=DatasetDetail)
def get_dataset(dataset_id: str) -> DatasetDetail:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    df = pd.read_csv(Path(row["data_path"]))
    health = DataHealthReport.model_validate_json(row["health_json"])
    return DatasetDetail(
        **_row_to_dataset_summary(row).model_dump(),
        health=health,
        preview_rows=_df_preview(df),
    )


@api_router.post("/datasets/{dataset_id}/clean")
def clean_dataset_endpoint(dataset_id: str) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    data_path = Path(row["data_path"])
    df = pd.read_csv(data_path)
    target_col = row["target_column"]
    cleaned_df, stats = clean_dataframe(df, target_column=target_col)
    cleaned_df.to_csv(data_path, index=False)

    health = analyze_health(cleaned_df, target_column=target_col)
    now = datetime.now(UTC).isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE datasets
            SET row_count = ?, health_score = ?, health_json = ?,
                eval_indices_json = NULL, is_cleaned = 1, updated_at = ?
            WHERE id = ?
            """,
            (len(cleaned_df), health.score, health.model_dump_json(), now, dataset_id),
        )
        updated = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()

    detail = DatasetDetail(
        **_row_to_dataset_summary(updated).model_dump(),
        health=health,
        preview_rows=_df_preview(cleaned_df),
    )
    return {"dataset": detail, "stats": stats}


@api_router.post("/datasets/{dataset_id}/auto-label")
def auto_label_endpoint(dataset_id: str, req: AutoLabelRequest) -> dict[str, Any]:
    try:
        return bootstrap_labels_for_dataset(
            dataset_id=dataset_id,
            text_column=req.text_column,
            candidate_labels=req.candidate_labels,
            mode=req.mode,
            n_clusters=req.n_clusters,
            llm_base_url=req.llm_base_url,
            llm_api_key=req.llm_api_key,
            llm_model=req.llm_model,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/datasets/{dataset_id}/labels")
def save_labels_endpoint(dataset_id: str, req: SaveLabelsRequest) -> dict[str, Any]:
    try:
        result = save_reviewed_labels(
            dataset_id=dataset_id,
            target_column=req.target_column,
            labels=req.labels,
        )
        detail = get_dataset(dataset_id)
        return {"summary": result, "dataset": detail}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get("/datasets/{dataset_id}/export-bundle")
def export_finetune_bundle_endpoint(
    dataset_id: str,
    fmt: Literal["chat", "alpaca", "sharegpt"] = Query(default="chat", alias="format"),
) -> Response:
    try:
        zip_bytes, filename = build_finetune_bundle_zip(dataset_id, fmt=fmt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@api_router.post("/models/train", response_model=ModelDetail)
def train_model_endpoint(req: TrainRequest) -> ModelDetail:
    try:
        return train_model_for_dataset(
            dataset_id=req.dataset_id,
            target_column=req.target_column,
            model_name=req.model_name,
            task_type=req.task_type,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get("/models", response_model=list[ModelDetail])
def list_models(dataset_id: str | None = None) -> list[ModelDetail]:
    with get_conn() as conn:
        if dataset_id:
            rows = conn.execute(
                "SELECT * FROM models WHERE dataset_id = ? ORDER BY version DESC",
                (dataset_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
    return [row_to_model_detail(r) for r in rows]


@api_router.get("/models/{model_id}", response_model=ModelDetail)
def get_model(model_id: str) -> ModelDetail:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Model not found.")
    return row_to_model_detail(row)


@api_router.post("/models/{model_id}/activate", response_model=ModelDetail)
def activate_model_endpoint(model_id: str) -> ModelDetail:
    try:
        return activate_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@api_router.post("/models/{model_id}/predict", response_model=PredictResponse)
def predict_endpoint(model_id: str, req: PredictRequest) -> PredictResponse:
    try:
        return run_prediction(model_id, req.input)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/{model_id}/predict/batch")
async def predict_batch_endpoint(
    model_id: str, file: UploadFile = File(...)
) -> dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Model not found.")

    raw = await file.read()
    filename = file.filename or "batch.csv"
    feature_cols: list[str] = loads(row["feature_columns_json"], [])
    try:
        inputs = extract_inference_inputs(raw, filename, feature_cols)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Batch file error: {exc}") from exc

    results = [run_prediction(model_id, item).model_dump() for item in inputs[:100]]
    return {"count": len(results), "results": results}


@api_router.get("/models/{model_id}/telemetry", response_model=TelemetrySummary)
def telemetry_endpoint(model_id: str) -> TelemetrySummary:
    try:
        return compute_telemetry_summary(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@api_router.post("/telemetry/events/{event_id}/feedback", response_model=TelemetryEventItem)
def feedback_endpoint(event_id: str, req: FeedbackRequest) -> TelemetryEventItem:
    try:
        return submit_feedback(event_id, req.status, req.corrected_label)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/{model_id}/retrain", response_model=RetrainResponse)
def retrain_endpoint(model_id: str) -> RetrainResponse:
    try:
        return retrain_with_corrections(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get("/models/{model_id}/report", response_class=HTMLResponse)
def report_endpoint(model_id: str) -> HTMLResponse:
    try:
        html_doc = render_html_report(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return HTMLResponse(content=html_doc)


app.include_router(api_router)
