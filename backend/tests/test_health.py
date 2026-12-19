"""Tests for the Data Health Engine and Auto-Clean."""

from __future__ import annotations

import pandas as pd

from modelpulse.health import analyze_health, clean_dataframe


def test_detects_duplicates_conflicts_imbalance_and_missing() -> None:
    rows = [
        {"text": f"Refund invoice {i} please", "label": "billing"} for i in range(16)
    ] + [
        {"text": f"App crashes on click {i}", "label": "bug"} for i in range(3)
    ]
    # Add exact duplicate
    rows.append({"text": "Refund invoice 0 please", "label": "billing"})
    # Add conflicting label on identical text
    rows.append({"text": "Refund invoice 1 please", "label": "bug"})
    # Add missing target
    rows.append({"text": "Orphan ticket without label", "label": None})

    df = pd.DataFrame(rows)
    report = analyze_health(df, target_column="label")

    assert report.duplicate_rows == 1
    assert report.conflicting_label_rows >= 2
    assert report.leakage_risk_rows >= 2
    assert "bug" in report.underrepresented_classes
    assert report.class_imbalance_ratio is not None and report.class_imbalance_ratio >= 4.0
    assert report.score < 70

    issue_codes = {i.code for i in report.issues}
    assert {"duplicate_rows", "conflicting_labels", "missing_target", "underrepresented_classes"}.issubset(
        issue_codes
    )


def test_auto_clean_resolves_issues() -> None:
    rows = [
        {"text": f"Billing question number {i}", "label": "billing"} for i in range(30)
    ] + [
        {"text": f"Software bug crash number {i}", "label": "bug"} for i in range(30)
    ]
    rows.append({"text": "Billing question number 0", "label": "billing"})
    rows.append({"text": "Billing question number 1", "label": "bug"})
    rows.append({"text": "Unlabeled row", "label": None})

    df = pd.DataFrame(rows)
    before = analyze_health(df, target_column="label")
    cleaned, stats = clean_dataframe(df, target_column="label")
    after = analyze_health(cleaned, target_column="label")

    assert stats["dropped_missing_targets"] == 1
    assert stats["dropped_duplicates"] >= 1
    assert stats["resolved_conflicts"] >= 1
    assert after.duplicate_rows == 0
    assert after.conflicting_label_rows == 0
    assert after.score > before.score
    assert after.score >= 95
