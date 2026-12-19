"""Enterprise-readiness baseline: API key auth, PII redaction, webhooks, Prometheus."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import Header, HTTPException

from modelpulse.db import get_conn

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")


@dataclass
class EnterpriseSettings:
    pii_redaction_enabled: bool = False
    drift_webhook_url: str | None = None


_SETTINGS = EnterpriseSettings(
    pii_redaction_enabled=os.environ.get("MODELPULSE_PII_REDACTION", "false").lower() == "true",
    drift_webhook_url=os.environ.get("MODELPULSE_DRIFT_WEBHOOK_URL") or None,
)
_ALERTED_MODELS: set[str] = set()


def get_enterprise_settings() -> EnterpriseSettings:
    return _SETTINGS


def update_enterprise_settings(
    pii_redaction_enabled: bool | None = None,
    drift_webhook_url: str | None = None,
) -> EnterpriseSettings:
    if pii_redaction_enabled is not None:
        _SETTINGS.pii_redaction_enabled = pii_redaction_enabled
    if drift_webhook_url is not None:
        _SETTINGS.drift_webhook_url = drift_webhook_url.strip() or None
    return _SETTINGS


def reset_alert_state() -> None:
    _ALERTED_MODELS.clear()


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce MODELPULSE_API_KEY on /api/* when configured; open by default locally."""
    expected = os.environ.get("MODELPULSE_API_KEY", "").strip()
    if not expected:
        return
    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != expected:
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Pass X-API-Key or Authorization: Bearer <key>.",
        )


def redact_pii_text(text: str) -> str:
    """Mask emails, SSNs, credit cards, and phone numbers in text."""
    out = EMAIL_RE.sub("[EMAIL]", text)
    out = SSN_RE.sub("[SSN]", out)
    out = CARD_RE.sub("[CARD]", out)
    out = PHONE_RE.sub("[PHONE]", out)
    return out


def redact_pii_dict(data: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for k, v in data.items():
        if isinstance(v, str):
            cleaned[k] = redact_pii_text(v)
        else:
            cleaned[k] = v
    return cleaned


def maybe_fire_drift_webhook(
    model_id: str,
    model_version: int,
    drift_status: str,
    drift_reason: str,
    total_requests: int,
    pending_corrections: int,
) -> bool:
    """POST JSON alert when a model enters retrain_recommended (deduplicated per model)."""
    url = _SETTINGS.drift_webhook_url or os.environ.get("MODELPULSE_DRIFT_WEBHOOK_URL")
    if not url:
        return False

    alert_key = f"{model_id}:v{model_version}"
    if drift_status != "retrain_recommended":
        _ALERTED_MODELS.discard(alert_key)
        return False

    if alert_key in _ALERTED_MODELS:
        return False

    payload = {
        "event": "modelpulse.drift.retrain_recommended",
        "model_id": model_id,
        "model_version": model_version,
        "drift_status": drift_status,
        "drift_reason": drift_reason,
        "total_requests": total_requests,
        "pending_corrections": pending_corrections,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    try:
        httpx.post(url, json=payload, timeout=3.0)
        _ALERTED_MODELS.add(alert_key)
        return True
    except Exception:
        return False


def render_prometheus_metrics() -> str:
    """Expose ModelPulse telemetry in Prometheus exposition text format."""
    with get_conn() as conn:
        models = conn.execute("SELECT id, name, version, active FROM models").fetchall()
        events = conn.execute(
            "SELECT model_id, latency_ms, confidence, estimated_cost_usd, frontier_baseline_cost_usd, feedback_status FROM telemetry_events"
        ).fetchall()

    by_model: dict[str, list[Any]] = {}
    for ev in events:
        by_model.setdefault(ev["model_id"], []).append(ev)

    lines = [
        "# HELP modelpulse_predictions_total Total inference requests logged by ModelPulse.",
        "# TYPE modelpulse_predictions_total counter",
        f"modelpulse_predictions_total {len(events)}",
        "# HELP modelpulse_model_predictions_total Inference requests per model.",
        "# TYPE modelpulse_model_predictions_total counter",
        "# HELP modelpulse_model_latency_avg_ms Average inference latency in milliseconds.",
        "# TYPE modelpulse_model_latency_avg_ms gauge",
        "# HELP modelpulse_model_confidence_avg Average live prediction confidence.",
        "# TYPE modelpulse_model_confidence_avg gauge",
        "# HELP modelpulse_model_drift_status Drift status (0=healthy, 1=watch, 2=retrain_recommended).",
        "# TYPE modelpulse_model_drift_status gauge",
        "# HELP modelpulse_cost_saved_usd_total Estimated USD saved vs frontier LLM baseline.",
        "# TYPE modelpulse_cost_saved_usd_total counter",
    ]

    total_saved = 0.0
    for m in models:
        mid = m["id"]
        evs = by_model.get(mid, [])
        cnt = len(evs)
        avg_lat = sum(float(e["latency_ms"]) for e in evs) / cnt if cnt else 0.0
        avg_conf = sum(float(e["confidence"]) for e in evs) / cnt if cnt else 0.0
        corrected = sum(1 for e in evs if e["feedback_status"] == "corrected")
        drift_num = 2 if corrected >= 3 else (1 if corrected >= 1 else 0)
        saved = sum(
            max(0.0, float(e["frontier_baseline_cost_usd"]) - float(e["estimated_cost_usd"]))
            for e in evs
        )
        total_saved += saved

        lbl = f'model_id="{mid}",version="v{m["version"]}"'
        lines.append(f"modelpulse_model_predictions_total{{{lbl}}} {cnt}")
        lines.append(f"modelpulse_model_latency_avg_ms{{{lbl}}} {avg_lat:.4f}")
        lines.append(f"modelpulse_model_confidence_avg{{{lbl}}} {avg_conf:.4f}")
        lines.append(f"modelpulse_model_drift_status{{{lbl}}} {drift_num}")

    lines.append(f"modelpulse_cost_saved_usd_total {total_saved:.6f}")
    return "\n".join(lines) + "\n"
