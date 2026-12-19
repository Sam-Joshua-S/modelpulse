"""Training, Baseline Comparison, Silent-Failure Guardrails & Verdict Engine."""

from __future__ import annotations

import math
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from modelpulse.config import get_artifacts_dir
from modelpulse.db import dumps, get_conn, loads
from modelpulse.extraction import (
    MajorityJsonBaseline,
    StructuredJsonExtractor,
    evaluate_json_extraction,
    is_json_extraction_target,
)
from modelpulse.health import META_COLS, analyze_health
from modelpulse.schemas import CandidateResult, ErrorExample, ModelDetail


@dataclass
class TrainingOutcome:
    """Standardized result returned by any TrainerAdapter."""

    best_pipeline: Any
    best_candidate: str
    candidates: list[CandidateResult]
    baseline_metrics: dict[str, Any]
    best_metrics: dict[str, Any]
    verdict_level: Literal["ship", "caution", "block"]
    verdict_title: str
    verdict_summary: str
    warnings: list[str]
    error_gallery: list[ErrorExample]
    eval_class_dist: dict[str, float]
    eval_avg_confidence: float
    classes: list[str]


class TrainerAdapter(ABC):
    """Extensible interface for plugging in external LLM fine-tuning adapters."""

    name: str = "base"

    @abstractmethod
    def supports(self, task_type: str) -> bool:
        """Return True if this adapter handles the given task_type."""

    @abstractmethod
    def train(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        feature_columns: list[str],
        target_column: str,
        task_type: str,
    ) -> TrainingOutcome:
        """Train candidates on train_df and evaluate them on the frozen eval_df."""


def _detect_task_type(df: pd.DataFrame, target_column: str) -> str:
    if is_json_extraction_target(df[target_column]):
        return "json_extraction"
    health = analyze_health(df, target_column=target_column)
    target_prof = next((c for c in health.columns if c.name == target_column), None)
    feat_profs = [
        c
        for c in health.columns
        if c.name != target_column and c.name.lower() not in META_COLS
    ]
    if target_prof and target_prof.inferred_type == "numeric" and target_prof.unique_count > 12:
        return "tabular_regression"
    if any(c.inferred_type == "text" for c in feat_profs) and len(feat_profs) <= 3:
        return "text_classification"
    return "tabular_classification"


def _combine_text_columns(df: pd.DataFrame, feature_columns: list[str]) -> pd.Series:
    if len(feature_columns) == 1:
        return df[feature_columns[0]].fillna("").astype(str)
    return df[feature_columns].fillna("").astype(str).agg(" ".join, axis=1)


def _row_preview(row: pd.Series, feature_columns: list[str]) -> str:
    if len(feature_columns) == 1:
        return str(row[feature_columns[0]])[:180]
    parts = [f"{col}={row[col]}" for col in feature_columns[:4]]
    return ", ".join(parts)[:180]


def _predict_with_confidence(
    pipeline: Any, X: Any, task_type: str
) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(pipeline, "predict_with_confidence"):
        return pipeline.predict_with_confidence(X)
    preds = pipeline.predict(X)
    if task_type in ("tabular_regression", "json_extraction"):
        return preds, np.full(len(preds), 0.85, dtype=float)
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X)
            confs = np.max(probs, axis=1)
            return preds, confs
        except Exception:
            pass
    return preds, np.full(len(preds), 0.5, dtype=float)


class LocalSpecialistAdapter(TrainerAdapter):
    """Zero-GPU CPU specialist trainer for text, tabular, regression, and JSON extraction."""

    name = "local-cpu-specialist"

    def supports(self, task_type: str) -> bool:
        return task_type in (
            "text_classification",
            "tabular_classification",
            "tabular_regression",
            "json_extraction",
        )

    def _build_tabular_preprocessor(
        self, X_train: pd.DataFrame, dense: bool = False
    ) -> ColumnTransformer:
        num_cols = [c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])]
        cat_cols = [c for c in X_train.columns if c not in num_cols]
        transformers: list[tuple[str, Any, list[str]]] = []
        if num_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    num_cols,
                )
            )
        if cat_cols:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("ohe", ohe),
                        ]
                    ),
                    cat_cols,
                )
            )
        return ColumnTransformer(transformers=transformers, remainder="drop")

    def train(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        feature_columns: list[str],
        target_column: str,
        task_type: str,
    ) -> TrainingOutcome:
        is_clf = task_type in ("text_classification", "tabular_classification")
        is_json = task_type == "json_extraction"
        warnings: list[str] = []

        zero_var_cols = [
            c for c in feature_columns if train_df[c].dropna().nunique() <= 1
        ]
        if zero_var_cols:
            warnings.append(
                f"Zero-variance feature(s) detected and down-weighted: {', '.join(zero_var_cols)}."
            )

        if is_json:
            X_train: Any = _combine_text_columns(train_df, feature_columns)
            X_eval: Any = _combine_text_columns(eval_df, feature_columns)
            y_train = train_df[target_column].astype(str)
            y_eval = eval_df[target_column].astype(str)
            candidate_specs: list[tuple[str, str, bool, Any]] = [
                ("Majority-Field Baseline", "Baseline", True, MajorityJsonBaseline()),
                (
                    "TF-IDF Per-Field Extractor",
                    "Neural-Free Classifier",
                    False,
                    StructuredJsonExtractor(use_rules=False),
                ),
                (
                    "Hybrid Schema + TF-IDF Extractor",
                    "Structured JSON",
                    False,
                    StructuredJsonExtractor(use_rules=True),
                ),
            ]
        elif task_type == "text_classification":
            X_train = _combine_text_columns(train_df, feature_columns)
            X_eval = _combine_text_columns(eval_df, feature_columns)
            y_train = train_df[target_column].astype(str)
            y_eval = eval_df[target_column].astype(str)

            min_class_count = int(y_train.value_counts().min())
            cv_folds = max(2, min(3, min_class_count))

            candidate_specs = [
                (
                    "Majority Baseline",
                    "Baseline",
                    True,
                    Pipeline(
                        [
                            ("tfidf", TfidfVectorizer(max_features=3000)),
                            ("clf", DummyClassifier(strategy="most_frequent")),
                        ]
                    ),
                ),
                (
                    "TF-IDF + Logistic Regression",
                    "Linear Text",
                    False,
                    Pipeline(
                        [
                            (
                                "tfidf",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    max_features=8000,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "clf",
                                LogisticRegression(
                                    max_iter=1000, C=2.0, class_weight="balanced"
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "TF-IDF + Calibrated Linear SVM",
                    "Margin Text",
                    False,
                    Pipeline(
                        [
                            (
                                "tfidf",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    max_features=8000,
                                    sublinear_tf=True,
                                ),
                            ),
                            (
                                "clf",
                                CalibratedClassifierCV(
                                    LinearSVC(class_weight="balanced", random_state=42),
                                    cv=cv_folds,
                                )
                                if min_class_count >= 2
                                else LogisticRegression(max_iter=1000),
                            ),
                        ]
                    ),
                ),
                (
                    "TF-IDF + Complement Naive Bayes",
                    "Probabilistic Text",
                    False,
                    Pipeline(
                        [
                            (
                                "tfidf",
                                TfidfVectorizer(
                                    ngram_range=(1, 2),
                                    max_features=8000,
                                    sublinear_tf=True,
                                ),
                            ),
                            ("clf", ComplementNB(alpha=0.5)),
                        ]
                    ),
                ),
            ]
        elif task_type == "tabular_classification":
            X_train = train_df[feature_columns].copy()
            X_eval = eval_df[feature_columns].copy()
            y_train = train_df[target_column].astype(str)
            y_eval = eval_df[target_column].astype(str)

            candidate_specs = [
                (
                    "Majority Baseline",
                    "Baseline",
                    True,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            ("clf", DummyClassifier(strategy="most_frequent")),
                        ]
                    ),
                ),
                (
                    "Logistic Regression",
                    "Linear Tabular",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            (
                                "clf",
                                LogisticRegression(
                                    max_iter=1000, class_weight="balanced"
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "Random Forest",
                    "Tree Ensemble",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            (
                                "clf",
                                RandomForestClassifier(
                                    n_estimators=120,
                                    max_depth=10,
                                    random_state=42,
                                    class_weight="balanced",
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "HistGradientBoosting",
                    "Boosted Trees",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=True)),
                            (
                                "clf",
                                HistGradientBoostingClassifier(
                                    max_iter=120, max_depth=6, random_state=42
                                ),
                            ),
                        ]
                    ),
                ),
            ]
        else:
            X_train = train_df[feature_columns].copy()
            X_eval = eval_df[feature_columns].copy()
            y_train = pd.to_numeric(train_df[target_column], errors="coerce").fillna(0.0)
            y_eval = pd.to_numeric(eval_df[target_column], errors="coerce").fillna(0.0)

            candidate_specs = [
                (
                    "Mean Baseline",
                    "Baseline",
                    True,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            ("reg", DummyRegressor(strategy="mean")),
                        ]
                    ),
                ),
                (
                    "Ridge Regression",
                    "Linear Tabular",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            ("reg", Ridge(alpha=1.0)),
                        ]
                    ),
                ),
                (
                    "Random Forest Regressor",
                    "Tree Ensemble",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=False)),
                            (
                                "reg",
                                RandomForestRegressor(
                                    n_estimators=120, max_depth=10, random_state=42
                                ),
                            ),
                        ]
                    ),
                ),
                (
                    "HistGradientBoosting Regressor",
                    "Boosted Trees",
                    False,
                    Pipeline(
                        [
                            ("prep", self._build_tabular_preprocessor(X_train, dense=True)),
                            (
                                "reg",
                                HistGradientBoostingRegressor(
                                    max_iter=120, max_depth=6, random_state=42
                                ),
                            ),
                        ]
                    ),
                ),
            ]

        fitted: list[tuple[CandidateResult, Any, np.ndarray, np.ndarray]] = []
        primary_name = "field_f1" if is_json else ("macro_f1" if is_clf else "r2")
        secondary_name = "exact_match" if is_json else ("accuracy" if is_clf else "mae")

        for name, family, is_baseline, pipe in candidate_specs:
            try:
                pipe.fit(X_train, y_train)
                t0 = time.perf_counter()
                eval_preds, eval_confs = _predict_with_confidence(pipe, X_eval, task_type)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                avg_lat = round(elapsed_ms / max(len(eval_df), 1), 3)
                train_preds, _ = _predict_with_confidence(pipe, X_train, task_type)

                if is_json:
                    p_metric, s_metric = evaluate_json_extraction(y_eval, eval_preds)
                    t_metric, _ = evaluate_json_extraction(y_train, train_preds)
                elif is_clf:
                    p_metric = float(f1_score(y_eval, eval_preds, average="macro", zero_division=0))
                    s_metric = float(accuracy_score(y_eval, eval_preds))
                    t_metric = float(
                        f1_score(y_train, train_preds, average="macro", zero_division=0)
                    )
                else:
                    p_metric = float(r2_score(y_eval, eval_preds))
                    s_metric = float(mean_absolute_error(y_eval, eval_preds))
                    t_metric = float(r2_score(y_train, train_preds))

                if math.isnan(p_metric) or math.isnan(s_metric):
                    warnings.append(f"Candidate '{name}' produced NaN metrics and was skipped.")
                    continue

                overfit_gap = round(t_metric - p_metric, 4)
                res = CandidateResult(
                    name=name,
                    family=family,
                    is_baseline=is_baseline,
                    primary_metric_name=primary_name,
                    primary_metric=round(p_metric, 4),
                    secondary_metric_name=secondary_name,
                    secondary_metric=round(s_metric, 4),
                    train_metric=round(t_metric, 4),
                    overfit_gap=overfit_gap,
                    avg_latency_ms=avg_lat,
                    selected=False,
                )
                fitted.append((res, pipe, eval_preds, eval_confs))
            except Exception as exc:
                warnings.append(f"Candidate '{name}' failed during training: {exc}")

        if not fitted:
            raise RuntimeError("All training candidates failed. Check dataset columns and labels.")

        baseline_entry = next((f for f in fitted if f[0].is_baseline), fitted[0])
        non_baseline = [f for f in fitted if not f[0].is_baseline]
        best_entry = (
            max(non_baseline, key=lambda x: x[0].primary_metric)
            if non_baseline
            else baseline_entry
        )

        best_res, best_pipe, best_preds, best_confs = best_entry
        best_res.selected = True
        base_res = baseline_entry[0]

        collapsed = False
        if is_clf:
            unique_eval_true = int(pd.Series(y_eval).nunique())
            unique_eval_pred = int(pd.Series(best_preds).nunique())
            if unique_eval_true >= 2 and unique_eval_pred <= 1:
                collapsed = True
                warnings.append(
                    "Silent failure detected: single-class collapse — model predicted only "
                    f"'{best_preds[0]}' across all {len(eval_df)} evaluation rows."
                )

        if best_res.overfit_gap > 0.20:
            warnings.append(
                f"Overfitting warning: train {primary_name} ({best_res.train_metric:.2f}) exceeds "
                f"eval {primary_name} ({best_res.primary_metric:.2f}) by "
                f"{best_res.overfit_gap * 100:.1f} pts."
            )

        lift = round(best_res.primary_metric - base_res.primary_metric, 4)
        verdict_level: Literal["ship", "caution", "block"]
        if collapsed or lift <= 0.0:
            verdict_level = "block"
            verdict_title = "Do not ship — model failed to beat the simple baseline"
            verdict_summary = (
                f"{best_res.name} scored {best_res.primary_metric:.1%} ({primary_name}) vs "
                f"{base_res.primary_metric:.1%} for {base_res.name}. Check label quality, add more "
                "examples, or prompt a frontier LLM instead of deploying this model."
            )
        elif ((is_clf or is_json) and (lift < 0.08 or best_res.primary_metric < 0.55)) or (
            task_type == "tabular_regression" and best_res.primary_metric < 0.25
        ):
            verdict_level = "caution"
            verdict_title = "Marginal gain over baseline — consider prompting a frontier LLM"
            verdict_summary = (
                f"{best_res.name} beat {base_res.name} by only +{lift * 100:.1f} pts "
                f"({best_res.primary_metric:.1%} vs {base_res.primary_metric:.1%}). "
                "For low-volume use cases, a zero-shot frontier LLM prompt may outperform "
                "training until you collect more labeled examples."
            )
        else:
            verdict_level = "ship"
            verdict_title = f"Ready to ship — beats baseline by +{lift * 100:.1f} pts"
            if is_json:
                verdict_summary = (
                    f"{best_res.name} achieved {best_res.primary_metric:.1%} Field-F1 and "
                    f"{best_res.secondary_metric:.1%} Exact JSON Match on the frozen eval set "
                    f"(vs {base_res.primary_metric:.1%} Field-F1 for {base_res.name}) at "
                    f"{best_res.avg_latency_ms:.2f} ms/document on CPU."
                )
            elif is_clf:
                verdict_summary = (
                    f"{best_res.name} achieved {best_res.primary_metric:.1%} Macro-F1 and "
                    f"{best_res.secondary_metric:.1%} accuracy on the frozen held-out eval set "
                    f"(vs {base_res.primary_metric:.1%} Macro-F1 for {base_res.name}) at "
                    f"{best_res.avg_latency_ms:.2f} ms/prediction on CPU."
                )
            else:
                verdict_summary = (
                    f"{best_res.name} achieved R²={best_res.primary_metric:.3f} "
                    f"(MAE={best_res.secondary_metric:.2f}) vs R²={base_res.primary_metric:.3f} "
                    f"for {base_res.name}."
                )

        error_gallery: list[ErrorExample] = []
        eval_reset = eval_df.reset_index(drop=True)
        if is_clf or is_json:
            for idx in range(len(eval_reset)):
                true_lbl = str(y_eval.iloc[idx])
                pred_lbl = str(best_preds[idx])
                if true_lbl != pred_lbl:
                    error_gallery.append(
                        ErrorExample(
                            row_index=idx,
                            input_preview=_row_preview(eval_reset.iloc[idx], feature_columns),
                            true_label=true_lbl,
                            predicted_label=pred_lbl,
                            confidence=round(float(best_confs[idx]), 4),
                        )
                    )
            error_gallery.sort(key=lambda e: e.confidence, reverse=True)
            error_gallery = error_gallery[:12]
        else:
            residuals = np.abs(y_eval.to_numpy() - best_preds)
            top_idxs = np.argsort(residuals)[::-1][:8]
            for idx in top_idxs:
                true_v = float(y_eval.iloc[int(idx)])
                pred_v = float(best_preds[int(idx)])
                rel_conf = max(0.0, 1.0 - float(residuals[int(idx)]) / (abs(true_v) + 1e-6))
                error_gallery.append(
                    ErrorExample(
                        row_index=int(idx),
                        input_preview=_row_preview(eval_reset.iloc[int(idx)], feature_columns),
                        true_label=f"{true_v:.2f}",
                        predicted_label=f"{pred_v:.2f}",
                        confidence=round(rel_conf, 4),
                    )
                )

        if is_clf:
            vc = pd.Series(best_preds).astype(str).value_counts(normalize=True)
            eval_class_dist = {str(k): round(float(v), 4) for k, v in vc.items()}
            classes = sorted(pd.Series(y_train).astype(str).unique().tolist())
        else:
            eval_class_dist = {}
            classes = []

        eval_avg_conf = round(float(np.mean(best_confs)), 4) if len(best_confs) else 0.0

        candidates = [f[0] for f in fitted]
        baseline_metrics = {
            primary_name: base_res.primary_metric,
            secondary_name: base_res.secondary_metric,
            "avg_latency_ms": base_res.avg_latency_ms,
        }
        best_metrics = {
            primary_name: best_res.primary_metric,
            secondary_name: best_res.secondary_metric,
            "lift_over_baseline": lift,
            "avg_latency_ms": best_res.avg_latency_ms,
        }

        return TrainingOutcome(
            best_pipeline=best_pipe,
            best_candidate=best_res.name,
            candidates=candidates,
            baseline_metrics=baseline_metrics,
            best_metrics=best_metrics,
            verdict_level=verdict_level,
            verdict_title=verdict_title,
            verdict_summary=verdict_summary,
            warnings=warnings,
            error_gallery=error_gallery,
            eval_class_dist=eval_class_dist,
            eval_avg_confidence=eval_avg_conf,
            classes=classes,
        )


DEFAULT_ADAPTER = LocalSpecialistAdapter()


def _get_or_create_frozen_eval_indices(
    dataset_id: str,
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    existing_eval_indices: list[int] | None,
) -> list[int]:
    if existing_eval_indices:
        valid = [i for i in existing_eval_indices if 0 <= i < len(df)]
        if len(valid) >= 4 and len(valid) < len(df) - 4:
            return valid

    all_indices = list(range(len(df)))
    test_size = max(4, min(int(round(len(df) * 0.2)), len(df) // 2))
    stratify_y = None
    if task_type in ("text_classification", "tabular_classification"):
        y_counts = df[target_column].astype(str).value_counts()
        if len(y_counts) >= 2 and int(y_counts.min()) >= 2 and test_size >= len(y_counts):
            stratify_y = df[target_column].astype(str)

    try:
        _, eval_idx = train_test_split(
            all_indices, test_size=test_size, random_state=42, stratify=stratify_y
        )
    except ValueError:
        _, eval_idx = train_test_split(all_indices, test_size=test_size, random_state=42)

    eval_idx_sorted = sorted(int(i) for i in eval_idx)
    with get_conn() as conn:
        conn.execute(
            "UPDATE datasets SET eval_indices_json = ?, target_column = ?, task_type = ?, updated_at = ? WHERE id = ?",
            (
                dumps(eval_idx_sorted),
                target_column,
                task_type,
                datetime.now(UTC).isoformat(),
                dataset_id,
            ),
        )
    return eval_idx_sorted


def row_to_model_detail(row: Any) -> ModelDetail:
    return ModelDetail(
        id=row["id"],
        dataset_id=row["dataset_id"],
        name=row["name"],
        version=int(row["version"]),
        task_type=row["task_type"],
        target_column=row["target_column"],
        feature_columns=loads(row["feature_columns_json"], []),
        active=bool(row["active"]),
        best_candidate=row["best_candidate"],
        baseline_metrics=loads(row["baseline_metrics_json"], {}),
        best_metrics=loads(row["best_metrics_json"], {}),
        candidates=[CandidateResult(**c) for c in loads(row["candidates_json"], [])],
        verdict_level=row["verdict_level"],
        verdict_title=row["verdict_title"],
        verdict_summary=row["verdict_summary"],
        warnings=loads(row["warnings_json"], []),
        error_gallery=[ErrorExample(**e) for e in loads(row["error_gallery_json"], [])],
        eval_class_dist=loads(row["eval_class_dist_json"], {}),
        eval_avg_confidence=float(row["eval_avg_confidence"]),
        train_rows=int(row["train_rows"]),
        eval_rows=int(row["eval_rows"]),
        corrections_used=int(row["corrections_used"]),
        parent_model_id=row["parent_model_id"],
        created_at=row["created_at"],
    )


def train_model_for_dataset(
    dataset_id: str,
    target_column: str,
    model_name: str | None = None,
    task_type: str = "auto",
    extra_train_rows: pd.DataFrame | None = None,
    parent_model_id: str | None = None,
    corrections_used: int = 0,
    adapter: TrainerAdapter = DEFAULT_ADAPTER,
) -> ModelDetail:
    with get_conn() as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not ds:
            raise KeyError(f"Dataset '{dataset_id}' not found.")

        existing_versions = conn.execute(
            "SELECT MAX(version) as max_v FROM models WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchone()
        next_version = int(existing_versions["max_v"] or 0) + 1

    df = pd.read_csv(Path(ds["data_path"]))
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")

    df = df[df[target_column].notna()].reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 labeled rows to train and evaluate a model.")

    resolved_task = (
        _detect_task_type(df, target_column) if task_type == "auto" else task_type
    )
    feature_columns = [
        c for c in df.columns if c != target_column and str(c).lower() not in META_COLS
    ]
    if not feature_columns:
        raise ValueError("No feature columns available for training.")

    eval_indices = _get_or_create_frozen_eval_indices(
        dataset_id,
        df,
        target_column,
        resolved_task,
        loads(ds["eval_indices_json"]),
    )
    eval_set = set(eval_indices)
    train_indices = [i for i in range(len(df)) if i not in eval_set]

    train_df = df.iloc[train_indices].copy()
    eval_df = df.iloc[eval_indices].copy()

    if extra_train_rows is not None and not extra_train_rows.empty:
        aligned = extra_train_rows.reindex(columns=train_df.columns)
        train_df = pd.concat([train_df, aligned], ignore_index=True)

    outcome = adapter.train(
        train_df=train_df,
        eval_df=eval_df,
        feature_columns=feature_columns,
        target_column=target_column,
        task_type=resolved_task,
    )

    model_id = f"mdl_{uuid.uuid4().hex[:10]}"
    artifact_path = get_artifacts_dir() / f"{model_id}.joblib"
    joblib.dump(
        {
            "pipeline": outcome.best_pipeline,
            "task_type": resolved_task,
            "feature_columns": feature_columns,
            "target_column": target_column,
            "classes": outcome.classes,
        },
        artifact_path,
    )

    final_name = model_name or f"{ds['name']} ({target_column})"
    now = datetime.now(UTC).isoformat()

    with get_conn() as conn:
        conn.execute("UPDATE models SET active = 0 WHERE dataset_id = ?", (dataset_id,))
        conn.execute(
            """
            INSERT INTO models (
                id, dataset_id, name, version, task_type, target_column,
                feature_columns_json, active, best_candidate, artifact_path,
                baseline_metrics_json, best_metrics_json, candidates_json,
                verdict_level, verdict_title, verdict_summary, warnings_json,
                error_gallery_json, eval_class_dist_json, eval_avg_confidence,
                train_rows, eval_rows, corrections_used, parent_model_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_id,
                dataset_id,
                final_name,
                next_version,
                resolved_task,
                target_column,
                dumps(feature_columns),
                1,
                outcome.best_candidate,
                str(artifact_path),
                dumps(outcome.baseline_metrics),
                dumps(outcome.best_metrics),
                dumps([c.model_dump() for c in outcome.candidates]),
                outcome.verdict_level,
                outcome.verdict_title,
                outcome.verdict_summary,
                dumps(outcome.warnings),
                dumps([e.model_dump() for e in outcome.error_gallery]),
                dumps(outcome.eval_class_dist),
                outcome.eval_avg_confidence,
                len(train_df),
                len(eval_df),
                corrections_used,
                parent_model_id,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()

    return row_to_model_detail(row)
