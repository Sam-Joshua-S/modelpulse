"""Tests for training, baselines, verdicts, silent-failure checks, and regression."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modelpulse.samples import build_saas_support_tickets, build_startup_churn_signals
from modelpulse.trainer import LocalSpecialistAdapter


def test_text_classification_ships_over_baseline() -> None:
    df = build_saas_support_tickets().drop_duplicates(subset=["ticket_text"]).reset_index(drop=True)
    split = int(len(df) * 0.8)
    adapter = LocalSpecialistAdapter()
    outcome = adapter.train(
        train_df=df.iloc[:split],
        eval_df=df.iloc[split:],
        feature_columns=["ticket_text"],
        target_column="category",
        task_type="text_classification",
    )
    assert outcome.verdict_level == "ship"
    assert outcome.best_metrics["macro_f1"] > outcome.baseline_metrics["macro_f1"] + 0.2
    assert len(outcome.candidates) == 4
    assert any(c.is_baseline for c in outcome.candidates)
    assert sum(1 for c in outcome.candidates if c.selected) == 1


def test_tabular_classification_and_zero_variance_warning() -> None:
    df = build_startup_churn_signals().drop_duplicates().reset_index(drop=True)
    df["constant_col"] = "always_same"
    split = int(len(df) * 0.8)
    feats = [c for c in df.columns if c != "churn_risk"]

    adapter = LocalSpecialistAdapter()
    outcome = adapter.train(
        train_df=df.iloc[:split],
        eval_df=df.iloc[split:],
        feature_columns=feats,
        target_column="churn_risk",
        task_type="tabular_classification",
    )
    assert outcome.verdict_level == "ship"
    assert any("Zero-variance" in w for w in outcome.warnings)
    assert outcome.best_metrics["macro_f1"] > 0.70


def test_tabular_regression() -> None:
    rng = np.random.default_rng(7)
    x1 = rng.uniform(10, 100, size=100)
    x2 = rng.uniform(1, 10, size=100)
    y = 3.5 * x1 - 12.0 * x2 + rng.normal(0, 5, size=100)
    df = pd.DataFrame({"spend": x1, "tickets": x2, "ltv": y})

    adapter = LocalSpecialistAdapter()
    outcome = adapter.train(
        train_df=df.iloc[:80],
        eval_df=df.iloc[80:],
        feature_columns=["spend", "tickets"],
        target_column="ltv",
        task_type="tabular_regression",
    )
    assert outcome.verdict_level == "ship"
    assert outcome.best_metrics["r2"] > 0.85
    assert len(outcome.error_gallery) > 0


def test_silent_failure_guardrail_on_random_noise() -> None:
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "f1": rng.normal(size=80),
            "f2": rng.normal(size=80),
            "label": ["majority"] * 72 + ["rare"] * 8,
        }
    )
    adapter = LocalSpecialistAdapter()
    outcome = adapter.train(
        train_df=df.iloc[:60],
        eval_df=df.iloc[60:],
        feature_columns=["f1", "f2"],
        target_column="label",
        task_type="tabular_classification",
    )
    assert outcome.verdict_level in ("block", "caution")
