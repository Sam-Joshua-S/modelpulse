"""Tests for v2 pain-point upgrades: auto-labeling, OpenAI migration, OCR, JSON extraction, export & enterprise."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from modelpulse.adapters import OpenAICompatibleAdapter
from modelpulse.api import app
from modelpulse.db import init_db
from modelpulse.enterprise import reset_alert_state, update_enterprise_settings
from modelpulse.ingestion import registry


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("MODELPULSE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("MODELPULSE_API_KEY", raising=False)
    update_enterprise_settings(pii_redaction_enabled=False, drift_webhook_url="")
    reset_alert_state()
    init_db()
    with TestClient(app) as c:
        yield c


def test_unlabeled_auto_labeling_discovery_and_review_save(client: TestClient) -> None:
    # Load unlabeled customer feedback sample
    res = client.post("/api/datasets/sample/unlabeled-customer-feedback")
    assert res.status_code == 200
    ds = res.json()
    assert ds["health"]["needs_labeling"] is True
    ds_id = ds["id"]

    # 1. Auto-discover clusters when no candidate labels supplied
    auto_disc = client.post(
        f"/api/datasets/{ds_id}/auto-label",
        json={"text_column": "text", "candidate_labels": [], "mode": "cpu", "n_clusters": 4},
    )
    assert auto_disc.status_code == 200
    assert len(auto_disc.json()["candidate_labels"]) == 4

    # 2. Bootstrap with explicit candidate labels
    boot = client.post(
        f"/api/datasets/{ds_id}/auto-label",
        json={
            "text_column": "text",
            "candidate_labels": ["billing", "bug_report", "feature_request", "account_access"],
            "mode": "cpu",
        },
    )
    assert boot.status_code == 200
    suggestions = boot.json()["suggestions"]
    assert len(suggestions) == ds["row_count"]

    # 3. Save human-reviewed labels -> dataset becomes trainable!
    reviewed = {str(s["row_index"]): s["suggested_label"] for s in suggestions}
    save_res = client.post(
        f"/api/datasets/{ds_id}/labels",
        json={"target_column": "category", "labels": reviewed},
    )
    assert save_res.status_code == 200
    updated_ds = save_res.json()["dataset"]
    assert updated_ds["target_column"] == "category"
    assert updated_ds["health"]["needs_labeling"] is False

    # 4. Train immediately on the newly labeled dataset
    train_res = client.post(
        "/api/models/train",
        json={"dataset_id": ds_id, "target_column": "category"},
    )
    assert train_res.status_code == 200
    assert train_res.json()["version"] == 1


def test_openai_chat_jsonl_import_and_migration_sample(client: TestClient) -> None:
    # Direct upload of OpenAI fine-tune Chat-JSONL
    records = [
        {
            "messages": [
                {"role": "system", "content": "Classify support intent."},
                {"role": "user", "content": f"Need refund for invoice {i}"},
                {"role": "assistant", "content": "refund_request"},
            ]
        }
        for i in range(10)
    ] + [
        {
            "messages": [
                {"role": "system", "content": "Classify support intent."},
                {"role": "user", "content": f"Production API 503 outage #{i}"},
                {"role": "assistant", "content": "technical_outage"},
            ]
        }
        for i in range(10)
    ]
    raw = "\n".join(json.dumps(r) for r in records).encode("utf-8")
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("legacy_4o_mini.jsonl", raw, "application/jsonl")},
    )
    assert up.status_code == 200
    ds = up.json()
    assert {"prompt", "target", "system_prompt"}.issubset(set(ds["columns"]))
    assert ds["target_column"] == "target"

    # Built-in 1-click OpenAI 4o-mini migration sample
    samp = client.post("/api/datasets/sample/openai-4o-mini-migration")
    assert samp.status_code == 200
    s_ds = samp.json()
    assert s_ds["row_count"] == 96
    trained = client.post(
        "/api/models/train",
        json={"dataset_id": s_ds["id"], "target_column": "target"},
    )
    assert trained.status_code == 200
    assert trained.json()["verdict_level"] == "ship"


def test_image_ocr_graceful_ingestion() -> None:
    img = Image.new("RGB", (320, 120), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    df, fmt = registry.parse(buf.getvalue(), "receipt_scan.png")
    assert fmt == "png"
    assert len(df) == 1
    assert "text" in df.columns
    assert "ocr_status" in df.columns


def test_structured_json_extraction_training_and_inference(client: TestClient) -> None:
    samp = client.post("/api/datasets/sample/invoice-json-extraction")
    assert samp.status_code == 200
    ds = samp.json()
    assert ds["task_type"] == "json_extraction"

    trained = client.post(
        "/api/models/train",
        json={"dataset_id": ds["id"], "target_column": "extracted_json"},
    )
    assert trained.status_code == 200
    mdl = trained.json()
    assert mdl["task_type"] == "json_extraction"
    assert mdl["verdict_level"] == "ship"
    assert mdl["best_metrics"]["field_f1"] >= 0.85

    pred = client.post(
        f"/api/models/{mdl['id']}/predict",
        json={"input": {"document_text": "Invoice from Stripe on 2026-08-15 for $299.00 (USD) — monthly payments subscription."}},
    )
    assert pred.status_code == 200
    parsed = json.loads(pred.json()["prediction"])
    assert parsed["vendor"] == "Stripe"
    assert parsed["amount"] == 299.0
    assert parsed["currency"] == "USD"


def test_finetune_bundle_export_and_openai_adapter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    samp = client.post("/api/datasets/sample/openai-4o-mini-migration")
    ds_id = samp.json()["id"]

    for fmt in ("chat", "alpaca", "sharegpt"):
        exp = client.get(f"/api/datasets/{ds_id}/export-bundle?format={fmt}")
        assert exp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(exp.content)) as zf:
            names = set(zf.namelist())
            assert {"train.jsonl", "eval.jsonl", "train_unsloth_trl.py", "eval_harness.py", "README.md"}.issubset(
                names
            )
            train_lines = [ln for ln in zf.read("train.jsonl").decode().splitlines() if ln.strip()]
            eval_lines = [ln for ln in zf.read("eval.jsonl").decode().splitlines() if ln.strip()]
            assert len(train_lines) > 0 and len(eval_lines) > 0

    # Mock OpenAICompatibleAdapter chat completions call
    import pandas as pd

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": "refund_request"}}]}

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _FakeResp())
    adapter = OpenAICompatibleAdapter(base_url="http://localhost:11434/v1", model_name="qwen2.5:3b")
    df = pd.DataFrame(
        {
            "prompt": ["refund me", "cancel now", "refund please", "outage"],
            "target": ["refund_request", "refund_request", "refund_request", "technical_outage"],
        }
    )
    out = adapter.train(df.iloc[:2], df.iloc[2:], ["prompt"], "target", "text_classification")
    assert out.best_candidate == "LLM (qwen2.5:3b)"


def test_enterprise_api_key_pii_redaction_webhook_and_prometheus(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. API key enforcement when MODELPULSE_API_KEY is set
    monkeypatch.setenv("MODELPULSE_API_KEY", "secret-studio-key")
    assert client.get("/api/health").status_code == 200  # health stays open
    assert client.get("/api/datasets").status_code == 401
    assert client.get("/api/datasets", headers={"X-API-Key": "secret-studio-key"}).status_code == 200
    assert (
        client.get("/api/datasets", headers={"Authorization": "Bearer secret-studio-key"}).status_code
        == 200
    )
    monkeypatch.delenv("MODELPULSE_API_KEY", raising=False)

    # 2. Enable PII redaction & webhook URL
    webhook_calls: list[dict[str, Any]] = []

    def _fake_post(url: str, json: dict[str, Any], timeout: float = 3.0) -> Any:
        webhook_calls.append({"url": url, "payload": json})
        return None

    monkeypatch.setattr(httpx, "post", _fake_post)

    s_res = client.post(
        "/api/settings/enterprise",
        json={
            "pii_redaction_enabled": True,
            "drift_webhook_url": "https://hooks.example.com/drift",
        },
    )
    assert s_res.status_code == 200
    assert s_res.json()["pii_redaction_enabled"] is True

    # Load + train + predict with PII in input
    ds_id = client.post("/api/datasets/sample/openai-4o-mini-migration").json()["id"]
    mdl_id = client.post(
        "/api/models/train",
        json={"dataset_id": ds_id, "target_column": "target"},
    ).json()["id"]

    event_ids: list[str] = []
    for i in range(4):
        p = client.post(
            f"/api/models/{mdl_id}/predict",
            json={
                "input": {
                    "prompt": f"Refund invoice for jane.doe{i}@acme.io phone 415-555-019{i} SSN 123-45-6789"
                }
            },
        )
        assert p.status_code == 200
        event_ids.append(p.json()["event_id"])

    # Verify PII was redacted in stored telemetry
    tel = client.get(f"/api/models/{mdl_id}/telemetry").json()
    preview = tel["recent_events"][0]["input_preview"]
    assert "jane.doe" not in preview
    assert "123-45-6789" not in preview
    assert "[EMAIL]" in preview and "[SSN]" in preview

    # Submit 3 corrections -> triggers retrain_recommended -> fires webhook!
    for eid in event_ids[:3]:
        client.post(
            f"/api/telemetry/events/{eid}/feedback",
            json={"status": "corrected", "corrected_label": "refund_request"},
        )

    assert len(webhook_calls) == 1
    assert webhook_calls[0]["url"] == "https://hooks.example.com/drift"
    assert webhook_calls[0]["payload"]["event"] == "modelpulse.drift.retrain_recommended"

    # 3. Prometheus /metrics endpoint
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "modelpulse_predictions_total 4" in metrics.text
    assert "modelpulse_model_drift_status{" in metrics.text
