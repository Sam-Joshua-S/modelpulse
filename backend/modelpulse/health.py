"""Data Health Engine — scores dataset readiness, detects unlabeled data & auto-cleans."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from modelpulse.extraction import is_json_extraction_target
from modelpulse.schemas import ColumnProfile, DataHealthReport, HealthIssue, TaskType

TARGET_NAME_HINTS = (
    "label",
    "target",
    "category",
    "class",
    "churn",
    "churn_risk",
    "intent",
    "sentiment",
    "outcome",
    "status",
    "y",
)
META_COLS = {"source_file", "page", "ocr_status", "system_prompt"}


def _infer_column_type(
    series: pd.Series,
) -> Literal["text", "numeric", "categorical", "boolean"]:
    non_null = series.dropna()
    if non_null.empty:
        return "categorical"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        unique = non_null.nunique()
        if unique <= 2 and set(non_null.unique()).issubset({0, 1}):
            return "boolean"
        return "numeric"
    str_vals = non_null.astype(str)
    avg_len = float(str_vals.str.len().mean())
    unique_ratio = non_null.nunique() / max(len(non_null), 1)
    if avg_len >= 24 or (avg_len >= 12 and unique_ratio > 0.5):
        return "text"
    return "categorical"


def suggest_target_and_task(
    df: pd.DataFrame, profiles: list[ColumnProfile]
) -> tuple[str | None, TaskType | None, bool]:
    """Return (suggested_target, suggested_task, needs_labeling)."""
    if df.empty:
        return None, None, True

    substantive = [p for p in profiles if p.name.lower() not in META_COLS]
    if len(substantive) < 2:
        # Unlabeled raw file (e.g. only 'text' + optional 'source_file'/'page')
        return None, None, True

    by_name = {p.name.lower(): p for p in substantive}
    suggested_target: str | None = None

    for hint in TARGET_NAME_HINTS:
        if hint in by_name:
            suggested_target = by_name[hint].name
            break

    if suggested_target is None:
        for p in reversed(substantive):
            if p.inferred_type in ("categorical", "boolean"):
                suggested_target = p.name
                break
    if suggested_target is None:
        suggested_target = substantive[-1].name

    if is_json_extraction_target(df[suggested_target]):
        return suggested_target, "json_extraction", False

    target_profile = next(p for p in profiles if p.name == suggested_target)
    feature_profiles = [p for p in substantive if p.name != suggested_target]

    if target_profile.inferred_type == "numeric" and target_profile.unique_count > 12:
        return suggested_target, "tabular_regression", False

    has_text_feature = any(p.inferred_type == "text" for p in feature_profiles)
    if has_text_feature and len(feature_profiles) <= 3:
        return suggested_target, "text_classification", False
    return suggested_target, "tabular_classification", False


def analyze_health(
    df: pd.DataFrame, target_column: str | None = None
) -> DataHealthReport:
    """Compute a 0-100 Data Health Score and plain-English diagnostics."""
    row_count = len(df)
    col_count = len(df.columns)
    profiles: list[ColumnProfile] = []

    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        non_null = s.dropna()
        samples = [str(v)[:80] for v in non_null.head(3).tolist()]
        profiles.append(
            ColumnProfile(
                name=str(col),
                inferred_type=_infer_column_type(s),
                missing_count=missing,
                missing_pct=round((missing / max(row_count, 1)) * 100, 1),
                unique_count=int(non_null.nunique()),
                sample_values=samples,
            )
        )

    suggested_target, suggested_task, needs_labeling = suggest_target_and_task(df, profiles)
    active_target = target_column if target_column in df.columns else suggested_target

    issues: list[HealthIssue] = []
    score = 100

    if needs_labeling:
        score -= 25
        issues.append(
            HealthIssue(
                code="unlabeled_dataset",
                severity="warning",
                title="No target label column detected yet",
                detail="This file contains raw unlabeled documents or notes without a target answer column.",
                recommendation="Use the Auto-Label & Rapid Review Studio below to bootstrap labels in seconds.",
                affected_rows=row_count,
            )
        )

    if row_count < 30:
        score -= 22
        issues.append(
            HealthIssue(
                code="small_dataset",
                severity="critical",
                title=f"Only {row_count} rows found",
                detail="Models need enough examples to generalize reliably without memorizing.",
                recommendation="Add at least 50-100 labeled examples or start with a sample dataset.",
                affected_rows=row_count,
            )
        )
    elif row_count < 60:
        score -= 8
        issues.append(
            HealthIssue(
                code="modest_dataset",
                severity="info",
                title=f"Modest dataset size ({row_count} rows)",
                detail="Enough for a quick baseline, though more examples will improve stability.",
                recommendation="Collect live predictions and corrections in Model Heartbeat to grow v2.",
                affected_rows=row_count,
            )
        )

    total_missing_cells = sum(p.missing_count for p in profiles)
    if total_missing_cells > 0:
        cols_with_missing = [p for p in profiles if p.missing_count > 0]
        target_missing = (
            int(df[active_target].isna().sum()) if active_target in df.columns else 0
        )
        if target_missing > 0:
            score -= min(20, 6 + target_missing)
            issues.append(
                HealthIssue(
                    code="missing_target",
                    severity="critical",
                    title=f"{target_missing} rows missing target '{active_target}'",
                    detail="Rows without a target label cannot be used for supervised training.",
                    recommendation="Click Auto-Clean Dataset to drop unlabeled rows before training.",
                    affected_rows=target_missing,
                )
            )
        else:
            score -= min(10, 3 * len(cols_with_missing))
            col_names = ", ".join(p.name for p in cols_with_missing[:3])
            issues.append(
                HealthIssue(
                    code="missing_values",
                    severity="warning",
                    title=f"{total_missing_cells} missing values in {col_names}",
                    detail="Missing feature values can degrade model accuracy if left unhandled.",
                    recommendation="Auto-Clean or the built-in training pipeline will impute them safely.",
                    affected_rows=total_missing_cells,
                )
            )

    dup_mask = df.duplicated(keep="first")
    duplicate_rows = int(dup_mask.sum())
    if duplicate_rows > 0:
        score -= min(18, 5 + duplicate_rows * 2)
        issues.append(
            HealthIssue(
                code="duplicate_rows",
                severity="warning",
                title=f"{duplicate_rows} exact duplicate rows detected",
                detail="Duplicate rows inflate validation scores and cause train/eval leakage.",
                recommendation="Click Auto-Clean Dataset to deduplicate before splitting.",
                affected_rows=duplicate_rows,
            )
        )

    conflicting_label_rows = 0
    leakage_risk_rows = duplicate_rows
    class_imbalance_ratio: float | None = None
    underrepresented_classes: list[str] = []

    if active_target and active_target in df.columns and col_count >= 2:
        feature_cols = [
            c for c in df.columns if c != active_target and str(c).lower() not in META_COLS
        ]
        if feature_cols:
            norm = df[feature_cols].fillna("").astype(str)
            key_series = norm.agg("||".join, axis=1)
            grouped = df.groupby(key_series)[active_target].nunique(dropna=True)
            conflict_keys = set(grouped[grouped > 1].index)
            if conflict_keys:
                conflicting_label_rows = int(key_series.isin(conflict_keys).sum())
                score -= min(22, 8 + conflicting_label_rows * 3)
                issues.append(
                    HealthIssue(
                        code="conflicting_labels",
                        severity="critical",
                        title=f"{conflicting_label_rows} rows have conflicting labels",
                        detail=(
                            "Identical inputs are labeled with different answers in "
                            f"'{active_target}', which confuses training."
                        ),
                        recommendation="Click Auto-Clean Dataset to resolve conflicts to the majority label.",
                        affected_rows=conflicting_label_rows,
                    )
                )

            key_counts = key_series.value_counts()
            repeated_keys = set(key_counts[key_counts > 1].index)
            leakage_risk_rows = int(key_series.isin(repeated_keys).sum())
            if leakage_risk_rows > duplicate_rows:
                score -= 6
                issues.append(
                    HealthIssue(
                        code="leakage_risk",
                        severity="warning",
                        title=f"{leakage_risk_rows} rows share identical inputs (leakage risk)",
                        detail="Identical inputs in both train and eval splits make accuracy look artificially high.",
                        recommendation="Auto-Clean removes duplicate inputs so the frozen eval set stays honest.",
                        affected_rows=leakage_risk_rows,
                    )
                )

        target_profile = next(p for p in profiles if p.name == active_target)
        if suggested_task != "json_extraction" and (
            target_profile.inferred_type in ("categorical", "boolean")
            or target_profile.unique_count <= 12
        ):
            counts = df[active_target].dropna().astype(str).value_counts()
            if len(counts) >= 2:
                max_c = int(counts.iloc[0])
                min_c = int(counts.iloc[-1])
                class_imbalance_ratio = round(max_c / max(min_c, 1), 2)
                underrepresented_classes = [
                    str(k) for k, v in counts.items() if int(v) < 5
                ]
                if underrepresented_classes:
                    score -= 15
                    issues.append(
                        HealthIssue(
                            code="underrepresented_classes",
                            severity="warning",
                            title=f"{len(underrepresented_classes)} class(es) have fewer than 5 examples",
                            detail=f"Rare labels: {', '.join(underrepresented_classes[:5])}.",
                            recommendation="Add more examples for rare labels or merge tiny classes.",
                            affected_rows=sum(
                                int(counts[c]) for c in underrepresented_classes
                            ),
                        )
                    )
                if class_imbalance_ratio >= 4.0:
                    score -= 10
                    issues.append(
                        HealthIssue(
                            code="class_imbalance",
                            severity="warning",
                            title=f"Class imbalance ratio is {class_imbalance_ratio}:1",
                            detail="The majority class dominates, so plain accuracy can be misleading.",
                            recommendation="ModelPulse automatically ranks candidates by Macro-F1 and compares against a majority baseline.",
                            affected_rows=row_count,
                        )
                    )

    score = max(0, min(100, score))
    grade: Literal["ready", "needs_attention", "at_risk"] = (
        "ready" if score >= 85 else ("needs_attention" if score >= 65 else "at_risk")
    )

    return DataHealthReport(
        score=score,
        grade=grade,
        row_count=row_count,
        column_count=col_count,
        duplicate_rows=duplicate_rows,
        conflicting_label_rows=conflicting_label_rows,
        leakage_risk_rows=leakage_risk_rows,
        class_imbalance_ratio=class_imbalance_ratio,
        underrepresented_classes=underrepresented_classes,
        suggested_target=suggested_target,
        suggested_task=suggested_task,
        needs_labeling=needs_labeling,
        columns=profiles,
        issues=issues,
    )


def clean_dataframe(
    df: pd.DataFrame, target_column: str | None = None
) -> tuple[pd.DataFrame, dict[str, int]]:
    cleaned = df.copy()
    stats = {
        "dropped_missing_targets": 0,
        "dropped_duplicates": 0,
        "resolved_conflicts": 0,
        "imputed_values": 0,
    }

    if target_column and target_column in cleaned.columns:
        before = len(cleaned)
        cleaned = cleaned[cleaned[target_column].notna()]
        cleaned = cleaned[cleaned[target_column].astype(str).str.strip() != ""]
        stats["dropped_missing_targets"] = before - len(cleaned)

    before = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    stats["dropped_duplicates"] = before - len(cleaned)

    if target_column and target_column in cleaned.columns and len(cleaned.columns) >= 2:
        feature_cols = [
            c
            for c in cleaned.columns
            if c != target_column and str(c).lower() not in META_COLS
        ]
        if feature_cols:
            norm = cleaned[feature_cols].fillna("").astype(str)
            keys = norm.agg("||".join, axis=1)
            cleaned["_mp_key"] = keys
            grouped = cleaned.groupby("_mp_key")[target_column].nunique()
            conflict_keys = set(grouped[grouped > 1].index)
            if conflict_keys:
                mode_map = (
                    cleaned[cleaned["_mp_key"].isin(conflict_keys)]
                    .groupby("_mp_key")[target_column]
                    .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0])
                    .to_dict()
                )
                mask = cleaned["_mp_key"].isin(conflict_keys)
                cleaned.loc[mask, target_column] = cleaned.loc[mask, "_mp_key"].map(
                    mode_map
                )
                stats["resolved_conflicts"] = int(mask.sum())
            before_dedup = len(cleaned)
            cleaned = cleaned.drop_duplicates(subset=["_mp_key"], keep="first")
            stats["dropped_duplicates"] += before_dedup - len(cleaned)
            cleaned = cleaned.drop(columns=["_mp_key"]).reset_index(drop=True)

    for col in cleaned.columns:
        if col == target_column:
            continue
        missing = int(cleaned[col].isna().sum())
        if missing > 0:
            if pd.api.types.is_numeric_dtype(cleaned[col]):
                median_val = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(0 if pd.isna(median_val) else median_val)
            else:
                mode_vals = cleaned[col].mode()
                fill_val = str(mode_vals.iloc[0]) if not mode_vals.empty else "unknown"
                cleaned[col] = cleaned[col].fillna(fill_val)
            stats["imputed_values"] += missing

    return cleaned, stats
