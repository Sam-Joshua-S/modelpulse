"""Unlabeled Raw Files -> Auto-Labeling & Rapid Human Review Studio."""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modelpulse.db import dumps, get_conn
from modelpulse.health import analyze_health

# Built-in domain keyword hints so zero-cost CPU auto-labeling works sharply out of the box
KEYWORD_HINTS: dict[str, str] = {
    "billing": "invoice charge refund payment card stripe receipt vat tax subscription price plan",
    "refund": "refund double charged overcharge money back credit reimburse invoice",
    "bug": "crash error 500 freeze broken bug fails hangs blank corrupt exception stacktrace",
    "bug_report": "crash error 500 freeze broken bug fails hangs blank corrupt exception",
    "feature": "feature request add support integrate would love wishlist dark mode sso export",
    "feature_request": "feature request add support integrate would love wishlist sso terraform",
    "access": "login password locked 2fa mfa sso invite permission 403 token session",
    "account_access": "login password locked 2fa mfa sso invite permission 403 token session",
    "cancel": "cancel terminate close deactivate stop billing renewal opt out churn",
    "cancellation": "cancel terminate close deactivate stop billing renewal opt out churn",
    "security": "soc2 gdpr hipaa audit compliance encryption vulnerability pentest privacy",
    "support": "help question issue how to guide documentation onboarding setup",
    "sales": "pricing enterprise quote demo annual contract seats procurement",
}


def discover_candidate_labels(
    df: pd.DataFrame, text_column: str, n_clusters: int = 4
) -> list[str]:
    """Auto-discover candidate label names from unlabeled text via TF-IDF + KMeans."""
    texts = df[text_column].fillna("").astype(str).tolist()
    k = max(2, min(n_clusters, len(texts) // 3 or 2))
    vec = TfidfVectorizer(stop_words="english", max_features=2000, ngram_range=(1, 1))
    X = vec.fit_transform(texts)
    if X.shape[1] == 0:
        return [f"cluster_{i + 1}" for i in range(k)]

    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    terms = np.array(vec.get_feature_names_out())
    discovered: list[str] = []
    used: set[str] = set()
    for center in km.cluster_centers_:
        top_idxs = center.argsort()[::-1][:3]
        raw_words = [re.sub(r"[^a-z0-9]+", "", str(terms[i]).lower()) for i in top_idxs]
        raw_words = [w for w in raw_words if len(w) >= 3]
        name = "_".join(raw_words[:2]) if raw_words else f"topic_{len(discovered) + 1}"
        while name in used:
            name = f"{name}_{len(discovered) + 1}"
        used.add(name)
        discovered.append(name)
    return discovered


def _cpu_auto_label(
    texts: list[str], candidate_labels: list[str]
) -> list[tuple[str, float]]:
    """Zero-cost CPU auto-labeler using TF-IDF similarity + KMeans fallback."""
    label_docs: list[str] = []
    for lbl in candidate_labels:
        clean = lbl.lower().strip()
        words = clean.replace("_", " ").replace("-", " ")
        hint = KEYWORD_HINTS.get(clean, "")
        if not hint:
            for key, val in KEYWORD_HINTS.items():
                if key in clean or clean in key:
                    hint = val
                    break
        label_docs.append(f"{words} {words} {hint}".strip())

    vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=5000)
    all_docs = texts + label_docs
    mat = vec.fit_transform(all_docs)
    text_mat = mat[: len(texts)]
    lbl_mat = mat[len(texts) :]

    sims = cosine_similarity(text_mat, lbl_mat)
    results: list[tuple[str, float]] = []
    for i in range(len(texts)):
        row_sims = sims[i]
        best_idx = int(np.argmax(row_sims))
        best_sim = float(row_sims[best_idx])
        if best_sim <= 0.001:
            # Soft fallback: assign deterministically by hash spread with low confidence so human reviews it
            best_idx = i % len(candidate_labels)
            conf = 0.32
        else:
            # Softmax-like calibration over similarities
            exps = np.exp((row_sims - np.max(row_sims)) * 6.0)
            conf = float(exps[best_idx] / np.sum(exps))
            conf = max(0.35, min(0.96, conf))
        results.append((candidate_labels[best_idx], round(conf, 4)))
    return results


def _llm_auto_label(
    texts: list[str],
    candidate_labels: list[str],
    base_url: str,
    api_key: str,
    model: str,
) -> list[tuple[str, float]]:
    """Optional OpenAI-compatible / Ollama LLM distillation auto-labeler."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    allowed = ", ".join(candidate_labels)
    out: list[tuple[str, float]] = []
    for text in texts:
        try:
            resp = httpx.post(
                endpoint,
                headers=headers,
                json={
                    "model": model,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                f"Classify the text into exactly one of these labels: [{allowed}]. "
                                "Reply with ONLY the label name."
                            ),
                        },
                        {"role": "user", "content": text[:1000]},
                    ],
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()
            matched = next(
                (lbl for lbl in candidate_labels if lbl.lower() in content.lower()),
                candidate_labels[0],
            )
            out.append((matched, 0.90))
        except Exception:
            # Fallback to CPU for any failed item
            fallback = _cpu_auto_label([text], candidate_labels)[0]
            out.append(fallback)
    return out


def bootstrap_labels_for_dataset(
    dataset_id: str,
    text_column: str,
    candidate_labels: list[str] | None = None,
    mode: Literal["cpu", "llm"] = "cpu",
    n_clusters: int = 4,
    llm_base_url: str | None = None,
    llm_api_key: str | None = None,
    llm_model: str | None = None,
) -> dict[str, Any]:
    with get_conn() as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found.")

    df = pd.read_csv(Path(ds["data_path"]))
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in dataset.")

    labels = [lbl.strip() for lbl in (candidate_labels or []) if lbl.strip()]
    if not labels:
        labels = discover_candidate_labels(df, text_column, n_clusters=n_clusters)

    texts = df[text_column].fillna("").astype(str).tolist()
    effective_mode = mode
    if mode == "llm":
        base_url = llm_base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        api_key = llm_api_key or os.environ.get("OPENAI_API_KEY", "")
        model = llm_model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        preds = _llm_auto_label(texts, labels, base_url, api_key, model)
    else:
        preds = _cpu_auto_label(texts, labels)

    suggestions = [
        {
            "row_index": idx,
            "text": texts[idx][:400],
            "suggested_label": lbl,
            "confidence": conf,
        }
        for idx, (lbl, conf) in enumerate(preds)
    ]

    return {
        "dataset_id": dataset_id,
        "text_column": text_column,
        "mode": effective_mode,
        "candidate_labels": labels,
        "total_rows": len(suggestions),
        "suggestions": suggestions,
    }


def save_reviewed_labels(
    dataset_id: str,
    target_column: str,
    labels: dict[int, str],
) -> dict[str, Any]:
    with get_conn() as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not ds:
        raise KeyError(f"Dataset '{dataset_id}' not found.")

    data_path = Path(ds["data_path"])
    df = pd.read_csv(data_path)
    col_name = target_column.strip() or "label"
    if col_name not in df.columns:
        df[col_name] = None

    applied = 0
    for idx, lbl in labels.items():
        if 0 <= int(idx) < len(df) and str(lbl).strip():
            df.at[int(idx), col_name] = str(lbl).strip()
            applied += 1

    df.to_csv(data_path, index=False)
    health = analyze_health(df, target_column=col_name)
    now = datetime.now(UTC).isoformat()

    with get_conn() as conn:
        conn.execute(
            """
            UPDATE datasets
            SET columns_json = ?, target_column = ?, task_type = ?,
                health_score = ?, health_json = ?, eval_indices_json = NULL, updated_at = ?
            WHERE id = ?
            """,
            (
                dumps([str(c) for c in df.columns]),
                col_name,
                health.suggested_task,
                health.score,
                health.model_dump_json(),
                now,
                dataset_id,
            ),
        )

    return {
        "dataset_id": dataset_id,
        "target_column": col_name,
        "labeled_rows": applied,
        "health_score": health.score,
        "suggested_task": health.suggested_task,
    }
