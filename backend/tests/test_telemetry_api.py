"""End-to-end API tests: ingest -> clean -> train -> predict -> drift -> retrain -> report."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modelpulse.api import app
from modelpulse.db import init_db


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("MODELPULSE_DATA_DIR", str(tmp_path))
    init_db()
    with TestClient(app) as c:
        yield c


def test_full_end_to_end_studio_loop(client: TestClient) -> None:
    # 1. Health & formats
    assert client.get("/api/health").status_code == 200
    fmts = client.get("/api/formats").json()["formats"]
    assert {"csv", "xlsx", "pdf", "docx", "jsonl", "txt", "zip"}.issubset(set(fmts))

    # 2. Load built-in sample dataset
    ds_res = client.post("/api/datasets/sample/saas-support-tickets")
    assert ds_res.status_code == 200
    ds = ds_res.json()
    ds_id = ds["id"]
    assert ds["health"]["duplicate_rows"] >= 3
    assert ds["health"]["conflicting_label_rows"] >= 2

    # 3. Auto-clean dataset
    clean_res = client.post(f"/api/datasets/{ds_id}/clean")
    assert clean_res.status_code == 200
    cleaned_ds = clean_res.json()["dataset"]
    assert cleaned_ds["health"]["duplicate_rows"] == 0
    assert cleaned_ds["health"]["conflicting_label_rows"] == 0
    assert cleaned_ds["health"]["score"] > ds["health"]["score"]

    # 4. Train v1
    train_res = client.post(
        "/api/models/train",
        json={"dataset_id": ds_id, "target_column": "category"},
    )
    assert train_res.status_code == 200
    v1 = train_res.json()
    assert v1["version"] == 1
    assert v1["verdict_level"] == "ship"
    assert v1["eval_rows"] > 10

    # 5. Live single predictions
    sample_inputs = [
        "We were double-charged on our monthly Visa invoice and need a refund.",
        "Dashboard crashes with 500 error whenever I export CSV.",
        "Please add Okta SAML SSO support for enterprise teams.",
        "Locked out after losing my phone authenticator 2FA codes.",
        "Cancel our subscription before next month's renewal.",
        "Strange ambiguous message with unclear intent xyz123.",
    ]
    event_ids: list[str] = []
    for text in sample_inputs:
        pred_res = client.post(
            f"/api/models/{v1['id']}/predict",
            json={"input": {"ticket_text": text}},
        )
        assert pred_res.status_code == 200
        body = pred_res.json()
        event_ids.append(body["event_id"])
        assert 0.0 <= body["confidence"] <= 1.0
        assert body["latency_ms"] >= 0.0

    # 6. Batch prediction from uploaded CSV
    batch_csv = b"ticket_text\nNeed W-9 tax invoice\nMobile app freezes on login\n"
    batch_res = client.post(
        f"/api/models/{v1['id']}/predict/batch",
        files={"file": ("batch.csv", batch_csv, "text/csv")},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["count"] == 2

    # 7. Submit human feedback (1 correct + 3 corrections -> triggers retrain_recommended)
    fb0 = client.post(
        f"/api/telemetry/events/{event_ids[0]}/feedback",
        json={"status": "correct"},
    )
    assert fb0.status_code == 200

    for eid, true_lbl in [
        (event_ids[1], "bug_report"),
        (event_ids[2], "feature_request"),
        (event_ids[5], "billing"),
    ]:
        fb = client.post(
            f"/api/telemetry/events/{eid}/feedback",
            json={"status": "corrected", "corrected_label": true_lbl},
        )
        assert fb.status_code == 200

    # 8. Check telemetry & drift summary
    tel_res = client.get(f"/api/models/{v1['id']}/telemetry")
    assert tel_res.status_code == 200
    tel = tel_res.json()
    assert tel["total_requests"] == 8
    assert tel["corrected_count"] == 3
    assert tel["drift_status"] == "retrain_recommended"
    assert tel["estimated_cost_saved_usd"] > 0
    assert len(tel["timeseries"]) >= 1

    # 9. One-click retrain v2 on exact same frozen eval set
    retrain_res = client.post(f"/api/models/{v1['id']}/retrain")
    assert retrain_res.status_code == 200
    retrain = retrain_res.json()
    v2 = retrain["new_model"]
    assert v2["version"] == 2
    assert v2["eval_rows"] == v1["eval_rows"]
    assert v2["train_rows"] == v1["train_rows"] + 3
    assert v2["corrections_used"] == 3
    assert v2["active"] is True

    # 10. Rollback to v1 and back to v2
    act = client.post(f"/api/models/{v1['id']}/activate")
    assert act.status_code == 200
    assert act.json()["active"] is True

    # 11. Shareable HTML report
    rep = client.get(f"/api/models/{v2['id']}/report")
    assert rep.status_code == 200
    assert "ModelPulse Report" in rep.text
    assert v2["best_candidate"] in rep.text
