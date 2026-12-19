"""End-to-End Inference, Telemetry, PII Redaction, Drift Webhooks, Retrain & HTML Report."""

from __future__ import annotations

import html
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from modelpulse.db import dumps, get_conn, loads
from modelpulse.enterprise import (
    get_enterprise_settings,
    maybe_fire_drift_webhook,
    redact_pii_dict,
    redact_pii_text,
)
from modelpulse.schemas import (
    ModelDetail,
    PredictResponse,
    RetrainResponse,
    TelemetryBucket,
    TelemetryEventItem,
    TelemetrySummary,
)
from modelpulse.trainer import row_to_model_detail, train_model_for_dataset

CPU_COST_PER_PREDICTION_USD = 0.000005
FRONTIER_LLM_COST_PER_PREDICTION_USD = 0.0025

_ARTIFACT_CACHE: dict[str, dict[str, Any]] = {}


def _load_artifact(artifact_path: str) -> dict[str, Any]:
    if artifact_path not in _ARTIFACT_CACHE:
        _ARTIFACT_CACHE[artifact_path] = joblib.load(Path(artifact_path))
    return _ARTIFACT_CACHE[artifact_path]


def _normalize_input(
    raw_input: dict[str, Any] | str, feature_columns: list[str]
) -> dict[str, Any]:
    if isinstance(raw_input, str):
        return {feature_columns[0]: raw_input}
    if len(feature_columns) == 1 and feature_columns[0] not in raw_input:
        val = raw_input.get("text") or raw_input.get("prompt") or next(iter(raw_input.values()), "")
        return {feature_columns[0]: str(val)}
    return {col: raw_input.get(col) for col in feature_columns}


def _preview_input(input_dict: dict[str, Any], feature_columns: list[str]) -> str:
    if len(feature_columns) == 1:
        return str(input_dict.get(feature_columns[0], ""))[:160]
    parts = [f"{k}={input_dict.get(k)}" for k in feature_columns[:4]]
    return ", ".join(parts)[:160]


def run_prediction(
    model_id: str, raw_input: dict[str, Any] | str
) -> PredictResponse:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if not row:
            raise KeyError(f"Model '{model_id}' not found.")

    artifact = _load_artifact(row["artifact_path"])
    pipeline = artifact["pipeline"]
    task_type: str = artifact["task_type"]
    feature_columns: list[str] = artifact["feature_columns"]

    input_dict = _normalize_input(raw_input, feature_columns)

    t0 = time.perf_counter()
    if task_type in ("text_classification", "json_extraction"):
        if len(feature_columns) == 1:
            X: Any = [str(input_dict.get(feature_columns[0], "") or "")]
        else:
            joined = " ".join(str(input_dict.get(c, "") or "") for c in feature_columns)
            X = [joined]
    else:
        X = pd.DataFrame([input_dict], columns=feature_columns)

    probabilities: dict[str, float] = {}
    if task_type == "json_extraction" and hasattr(pipeline, "predict_with_confidence"):
        preds_arr, confs_arr = pipeline.predict_with_confidence(X)
        prediction = str(preds_arr[0])
        confidence = round(float(confs_arr[0]), 4)
    else:
        pred_raw = pipeline.predict(X)[0]
        prediction = (
            f"{float(pred_raw):.2f}" if task_type == "tabular_regression" else str(pred_raw)
        )
        if task_type != "tabular_regression" and hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X)[0]
            classes = list(pipeline.classes_)
            probabilities = {
                str(cls): round(float(prob), 4)
                for cls, prob in sorted(
                    zip(classes, probs, strict=True), key=lambda x: x[1], reverse=True
                )
            }
            confidence = round(float(np.max(probs)), 4)
        else:
            confidence = 0.85

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    event_id = f"evt_{uuid.uuid4().hex[:10]}"
    now = datetime.now(UTC).isoformat()

    # Apply optional PII redaction before storing telemetry traces
    settings = get_enterprise_settings()
    stored_input = redact_pii_dict(input_dict) if settings.pii_redaction_enabled else input_dict
    preview = _preview_input(stored_input, feature_columns)
    if settings.pii_redaction_enabled:
        preview = redact_pii_text(preview)

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO telemetry_events (
                id, model_id, model_version, input_preview, input_json,
                prediction, confidence, probabilities_json, latency_ms,
                estimated_cost_usd, frontier_baseline_cost_usd,
                feedback_status, corrected_label, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'none', NULL, ?)
            """,
            (
                event_id,
                model_id,
                int(row["version"]),
                preview,
                dumps(stored_input),
                prediction,
                confidence,
                dumps(probabilities),
                latency_ms,
                CPU_COST_PER_PREDICTION_USD,
                FRONTIER_LLM_COST_PER_PREDICTION_USD,
                now,
            ),
        )

    return PredictResponse(
        event_id=event_id,
        model_id=model_id,
        model_version=int(row["version"]),
        prediction=prediction,
        confidence=confidence,
        probabilities=probabilities,
        latency_ms=latency_ms,
        estimated_cost_usd=CPU_COST_PER_PREDICTION_USD,
        frontier_baseline_cost_usd=FRONTIER_LLM_COST_PER_PREDICTION_USD,
        created_at=now,
    )


def submit_feedback(
    event_id: str,
    status: Literal["correct", "corrected"],
    corrected_label: str | None = None,
) -> TelemetryEventItem:
    if status == "corrected" and (not corrected_label or not corrected_label.strip()):
        raise ValueError("corrected_label is required when status='corrected'.")

    final_label = corrected_label.strip() if status == "corrected" and corrected_label else None
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT * FROM telemetry_events WHERE id = ?", (event_id,)
        ).fetchone()
        if not existing:
            raise KeyError(f"Telemetry event '{event_id}' not found.")
        conn.execute(
            "UPDATE telemetry_events SET feedback_status = ?, corrected_label = ? WHERE id = ?",
            (status, final_label, event_id),
        )
        updated = conn.execute(
            "SELECT * FROM telemetry_events WHERE id = ?", (event_id,)
        ).fetchone()

    # Evaluate drift & fire webhook if transition to retrain_recommended occurs
    compute_telemetry_summary(str(updated["model_id"]))
    return _row_to_event(updated)


def _row_to_event(row: Any) -> TelemetryEventItem:
    return TelemetryEventItem(
        id=row["id"],
        model_id=row["model_id"],
        model_version=int(row["model_version"]),
        input_preview=row["input_preview"],
        input_data=loads(row["input_json"], {}),
        prediction=row["prediction"],
        confidence=float(row["confidence"]),
        probabilities=loads(row["probabilities_json"], {}),
        latency_ms=float(row["latency_ms"]),
        estimated_cost_usd=float(row["estimated_cost_usd"]),
        frontier_baseline_cost_usd=float(row["frontier_baseline_cost_usd"]),
        feedback_status=row["feedback_status"],
        corrected_label=row["corrected_label"],
        created_at=row["created_at"],
    )


def compute_telemetry_summary(model_id: str) -> TelemetrySummary:
    with get_conn() as conn:
        model_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if not model_row:
            raise KeyError(f"Model '{model_id}' not found.")

        events = conn.execute(
            "SELECT * FROM telemetry_events WHERE model_id = ? ORDER BY created_at ASC",
            (model_id,),
        ).fetchall()

    eval_dist: dict[str, float] = loads(model_row["eval_class_dist_json"], {})
    eval_avg_conf = float(model_row["eval_avg_confidence"])
    total = len(events)

    if total == 0:
        return TelemetrySummary(
            model_id=model_id,
            model_version=int(model_row["version"]),
            total_requests=0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            avg_live_confidence=0.0,
            eval_avg_confidence=eval_avg_conf,
            confidence_delta=0.0,
            distribution_shift=0.0,
            eval_distribution=eval_dist,
            live_distribution={},
            verified_count=0,
            corrected_count=0,
            human_verified_accuracy=None,
            total_cost_usd=0.0,
            frontier_cost_usd=0.0,
            estimated_cost_saved_usd=0.0,
            drift_status="healthy",
            drift_reason="No live predictions yet. Try the Playground or call the API to start monitoring.",
            pending_corrections=0,
            timeseries=[],
            recent_events=[],
        )

    latencies = np.array([float(e["latency_ms"]) for e in events], dtype=float)
    confs = np.array([float(e["confidence"]) for e in events], dtype=float)
    p50 = round(float(np.percentile(latencies, 50)), 3)
    p95 = round(float(np.percentile(latencies, 95)), 3)
    avg_live_conf = round(float(np.mean(confs)), 4)
    conf_delta = round(avg_live_conf - eval_avg_conf, 4)

    preds = [str(e["prediction"]) for e in events]
    live_counts: dict[str, int] = {}
    for p in preds:
        live_counts[p] = live_counts.get(p, 0) + 1
    live_dist = {k: round(v / total, 4) for k, v in live_counts.items()}

    all_keys = set(eval_dist.keys()) | set(live_dist.keys())
    if all_keys and model_row["task_type"] not in ("tabular_regression", "json_extraction"):
        tv_shift = round(
            0.5 * sum(abs(live_dist.get(k, 0.0) - eval_dist.get(k, 0.0)) for k in all_keys),
            4,
        )
    else:
        tv_shift = 0.0

    correct_cnt = sum(1 for e in events if e["feedback_status"] == "correct")
    corrected_cnt = sum(1 for e in events if e["feedback_status"] == "corrected")
    verified_cnt = correct_cnt + corrected_cnt
    human_acc = round(correct_cnt / verified_cnt, 4) if verified_cnt > 0 else None

    total_cost = round(sum(float(e["estimated_cost_usd"]) for e in events), 6)
    frontier_cost = round(sum(float(e["frontier_baseline_cost_usd"]) for e in events), 6)
    saved_cost = round(max(0.0, frontier_cost - total_cost), 6)

    reasons: list[str] = []
    drift_status: Literal["healthy", "watch", "retrain_recommended"] = "healthy"

    if corrected_cnt >= 3:
        drift_status = "retrain_recommended"
        reasons.append(
            f"{corrected_cnt} human label corrections are ready to train v{int(model_row['version']) + 1}"
        )
    if human_acc is not None and verified_cnt >= 3 and human_acc < 0.75:
        drift_status = "retrain_recommended"
        reasons.append(f"human-verified accuracy dropped to {human_acc:.0%}")
    if total >= 5 and conf_delta < -0.10:
        drift_status = "retrain_recommended"
        reasons.append(
            f"live confidence dropped {abs(conf_delta) * 100:.1f} pts below eval ({avg_live_conf:.0%} vs {eval_avg_conf:.0%})"
        )
    if total >= 8 and tv_shift >= 0.30:
        drift_status = "retrain_recommended"
        reasons.append(f"prediction distribution shifted by {tv_shift:.0%} vs eval")

    if drift_status == "healthy":
        if total >= 4 and conf_delta < -0.05:
            drift_status = "watch"
            reasons.append(f"live confidence is {abs(conf_delta) * 100:.1f} pts below eval")
        if total >= 5 and tv_shift >= 0.18:
            drift_status = "watch"
            reasons.append(f"moderate class distribution shift ({tv_shift:.0%})")
        if corrected_cnt >= 1:
            drift_status = "watch"
            reasons.append(f"{corrected_cnt} human correction(s) logged")

    drift_reason = (
        "; ".join(reasons).capitalize() + "."
        if reasons
        else "Live confidence, latency, and class mix closely match the frozen eval set."
    )

    maybe_fire_drift_webhook(
        model_id=model_id,
        model_version=int(model_row["version"]),
        drift_status=drift_status,
        drift_reason=drift_reason,
        total_requests=total,
        pending_corrections=corrected_cnt,
    )

    num_buckets = min(10, total)
    bucket_size = max(1, (total + num_buckets - 1) // num_buckets)
    timeseries: list[TelemetryBucket] = []
    for idx in range(0, total, bucket_size):
        chunk = events[idx : idx + bucket_size]
        label = f"#{idx + 1}-{idx + len(chunk)}" if len(chunk) > 1 else f"#{idx + 1}"
        timeseries.append(
            TelemetryBucket(
                bucket=label,
                count=len(chunk),
                avg_confidence=round(
                    float(np.mean([float(c["confidence"]) for c in chunk])), 4
                ),
                avg_latency_ms=round(
                    float(np.mean([float(c["latency_ms"]) for c in chunk])), 3
                ),
            )
        )

    recent_events = [_row_to_event(e) for e in reversed(events[-50:])]

    return TelemetrySummary(
        model_id=model_id,
        model_version=int(model_row["version"]),
        total_requests=total,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        avg_live_confidence=avg_live_conf,
        eval_avg_confidence=eval_avg_conf,
        confidence_delta=conf_delta,
        distribution_shift=tv_shift,
        eval_distribution=eval_dist,
        live_distribution=live_dist,
        verified_count=verified_cnt,
        corrected_count=corrected_cnt,
        human_verified_accuracy=human_acc,
        total_cost_usd=total_cost,
        frontier_cost_usd=frontier_cost,
        estimated_cost_saved_usd=saved_cost,
        drift_status=drift_status,
        drift_reason=drift_reason,
        pending_corrections=corrected_cnt,
        timeseries=timeseries,
        recent_events=recent_events,
    )


def retrain_with_corrections(model_id: str) -> RetrainResponse:
    with get_conn() as conn:
        prev_row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if not prev_row:
            raise KeyError(f"Model '{model_id}' not found.")

        corrected_events = conn.execute(
            """
            SELECT te.* FROM telemetry_events te
            JOIN models m ON m.id = te.model_id
            WHERE m.dataset_id = ? AND te.feedback_status = 'corrected' AND te.corrected_label IS NOT NULL
            """,
            (prev_row["dataset_id"],),
        ).fetchall()

    prev_model = row_to_model_detail(prev_row)
    target_col = prev_model.target_column
    extra_rows: list[dict[str, Any]] = []
    for ev in corrected_events:
        row_dict = loads(ev["input_json"], {})
        row_dict[target_col] = ev["corrected_label"]
        extra_rows.append(row_dict)

    extra_df = pd.DataFrame(extra_rows) if extra_rows else None

    new_model = train_model_for_dataset(
        dataset_id=prev_model.dataset_id,
        target_column=prev_model.target_column,
        model_name=prev_model.name,
        task_type=prev_model.task_type,
        extra_train_rows=extra_df,
        parent_model_id=prev_model.id,
        corrections_used=len(extra_rows),
    )

    metric_name = (
        "field_f1"
        if prev_model.task_type == "json_extraction"
        else ("r2" if prev_model.task_type == "tabular_regression" else "macro_f1")
    )
    prev_val = float(prev_model.best_metrics.get(metric_name, 0.0))
    new_val = float(new_model.best_metrics.get(metric_name, 0.0))
    delta = round(new_val - prev_val, 4)
    improved = delta >= 0.0

    summary = (
        f"Trained v{new_model.version} with {len(extra_rows)} human correction(s) on the exact same "
        f"frozen eval set ({new_model.eval_rows} rows): {metric_name} moved from "
        f"{prev_val:.1%} to {new_val:.1%} ({delta * 100:+.1f} pts)."
    )

    return RetrainResponse(
        new_model=new_model,
        previous_model=prev_model,
        metric_delta=delta,
        metric_name=metric_name,
        improved=improved,
        summary=summary,
    )


def activate_model(model_id: str) -> ModelDetail:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if not row:
            raise KeyError(f"Model '{model_id}' not found.")
        conn.execute(
            "UPDATE models SET active = 0 WHERE dataset_id = ?", (row["dataset_id"],)
        )
        conn.execute("UPDATE models SET active = 1 WHERE id = ?", (model_id,))
        updated = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
    return row_to_model_detail(updated)


def render_html_report(model_id: str) -> str:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if not row:
            raise KeyError(f"Model '{model_id}' not found.")
        ds = conn.execute(
            "SELECT * FROM datasets WHERE id = ?", (row["dataset_id"],)
        ).fetchone()

    model = row_to_model_detail(row)
    telemetry = compute_telemetry_summary(model_id)

    verdict_colors = {
        "ship": ("#065f46", "#d1fae5"),
        "caution": ("#92400e", "#fef3c7"),
        "block": ("#991b1b", "#fee2e2"),
    }
    fg, bg = verdict_colors[model.verdict_level]
    saved_str = "$" + f"{telemetry.estimated_cost_saved_usd:.4f}"

    cand_rows = "".join(
        f"<tr><td>{html.escape(c.name)}{' ★' if c.selected else ''}</td>"
        f"<td>{html.escape(c.family)}</td>"
        f"<td>{c.primary_metric:.3f}</td>"
        f"<td>{c.secondary_metric:.3f}</td>"
        f"<td>{c.avg_latency_ms:.2f} ms</td></tr>"
        for c in model.candidates
    )

    err_rows = "".join(
        f"<tr><td>{html.escape(e.input_preview)}</td>"
        f"<td>{html.escape(e.true_label)}</td>"
        f"<td>{html.escape(e.predicted_label)}</td>"
        f"<td>{e.confidence:.0%}</td></tr>"
        for e in model.error_gallery[:8]
    ) or "<tr><td colspan='4'>Zero errors on the held-out eval set.</td></tr>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ModelPulse Report — {html.escape(model.name)} v{model.version}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 920px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 32px; box-shadow: 0 4px 20px rgba(15,23,42,0.04); }}
  h1 {{ margin: 0 0 4px; font-size: 24px; }}
  .sub {{ color: #64748b; font-size: 14px; margin-bottom: 24px; }}
  .verdict {{ background: {bg}; color: {fg}; padding: 16px 20px; border-radius: 12px; margin-bottom: 24px; }}
  .verdict strong {{ display: block; font-size: 16px; margin-bottom: 4px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 28px; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  h2 {{ font-size: 16px; margin: 24px 0 10px; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #f1f5f9; }}
  th {{ color: #475569; font-weight: 600; background: #f8fafc; }}
  .footer {{ margin-top: 28px; font-size: 12px; color: #94a3b8; text-align: right; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(model.name)} — v{model.version}</h1>
  <div class="sub">
    Dataset: {html.escape(ds['name'] if ds else model.dataset_id)} · Task: {html.escape(model.task_type)} ·
    Winner: {html.escape(model.best_candidate)} · Eval Split: {model.eval_rows} frozen rows
  </div>

  <div class="verdict">
    <strong>{html.escape(model.verdict_title)}</strong>
    <span>{html.escape(model.verdict_summary)}</span>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Live Predictions</div><div class="val">{telemetry.total_requests}</div></div>
    <div class="kpi"><div class="lbl">p95 Latency</div><div class="val">{telemetry.p95_latency_ms:.2f} ms</div></div>
    <div class="kpi"><div class="lbl">Drift Status</div><div class="val">{html.escape(telemetry.drift_status)}</div></div>
    <div class="kpi"><div class="lbl">Est. Saved vs LLM</div><div class="val">{saved_str}</div></div>
  </div>

  <h2>Candidate Benchmark</h2>
  <table>
    <thead><tr><th>Candidate</th><th>Family</th><th>Primary</th><th>Secondary</th><th>Latency</th></tr></thead>
    <tbody>{cand_rows}</tbody>
  </table>

  <h2>Model Heartbeat Summary</h2>
  <p style="font-size:14px;color:#334155;">{html.escape(telemetry.drift_reason)} Live confidence: {telemetry.avg_live_confidence:.1%} (Eval: {telemetry.eval_avg_confidence:.1%}). Distribution shift: {telemetry.distribution_shift:.1%}. Human corrections: {telemetry.corrected_count}.</p>

  <h2>Eval Error Gallery (Top Mistakes)</h2>
  <table>
    <thead><tr><th>Input Preview</th><th>True</th><th>Predicted</th><th>Confidence</th></tr></thead>
    <tbody>{err_rows}</tbody>
  </table>

  <div class="footer">Generated by ModelPulse · {html.escape(datetime.now(UTC).isoformat())}</div>
</div>
</body>
</html>"""
