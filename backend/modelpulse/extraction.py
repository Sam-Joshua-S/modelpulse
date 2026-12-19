"""Structured JSON Extraction task engine (text -> schema-validated JSON)."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

MONEY_RE = re.compile(r"(?:USD|EUR|GBP|INR|[$€£₹])\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")
CURRENCY_MAP = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR"}
CURRENCY_WORD_RE = re.compile(r"\b(USD|EUR|GBP|INR|CAD|AUD)\b")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/20\d{2})\b")


def try_parse_json_obj(val: Any) -> dict[str, Any] | None:
    if isinstance(val, dict):
        return val
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def is_json_extraction_target(series: pd.Series) -> bool:
    """Return True if >= 80% of non-null target values are JSON objects."""
    non_null = series.dropna()
    if len(non_null) < 4:
        return False
    parsed = sum(1 for v in non_null.head(50) if try_parse_json_obj(v) is not None)
    return (parsed / min(len(non_null), 50)) >= 0.80


def _infer_field_kind(field_name: str, values: list[Any]) -> str:
    lname = field_name.lower()
    if any(k in lname for k in ("amount", "total", "price", "cost", "spend", "salary")):
        return "amount"
    if "currency" in lname:
        return "currency"
    if "email" in lname:
        return "email"
    if "date" in lname:
        return "date"
    num_hits = sum(1 for v in values if isinstance(v, (int, float)))
    if num_hits >= len(values) * 0.8:
        return "amount"
    return "categorical"


def _extract_by_rule(text: str, kind: str, known_values: list[str]) -> tuple[Any, float] | None:
    if kind == "amount":
        m = MONEY_RE.search(text)
        if m:
            raw = m.group(1).replace(",", "")
            try:
                return round(float(raw), 2), 0.92
            except ValueError:
                pass
    elif kind == "currency":
        m = CURRENCY_WORD_RE.search(text)
        if m:
            return m.group(1), 0.95
        for sym, code in CURRENCY_MAP.items():
            if sym in text:
                return code, 0.90
    elif kind == "email":
        m = EMAIL_RE.search(text)
        if m:
            return m.group(0), 0.98
    elif kind == "date":
        m = DATE_RE.search(text)
        if m:
            return m.group(1), 0.95
    else:
        lower_text = text.lower()
        for val in sorted(known_values, key=len, reverse=True):
            if len(val) >= 3 and val.lower() in lower_text:
                return val, 0.93
    return None


class MajorityJsonBaseline:
    """Baseline that predicts the most frequent value for every JSON schema field."""

    def __init__(self) -> None:
        self.schema_keys: list[str] = []
        self.majority_obj: dict[str, Any] = {}
        self.classes_ = np.array(["json"])

    def fit(self, X: Any, y: Any) -> MajorityJsonBaseline:
        objs = [try_parse_json_obj(v) or {} for v in y]
        keys: list[str] = []
        for o in objs:
            for k in o:
                if k not in keys:
                    keys.append(k)
        self.schema_keys = keys
        self.majority_obj = {}
        for k in keys:
            vals = [o.get(k) for o in objs if k in o]
            if vals:
                most_common = Counter(vals).most_common(1)[0][0]
                self.majority_obj[k] = most_common
        return self

    def predict(self, X: Any) -> np.ndarray:
        out = json.dumps(self.majority_obj, sort_keys=True)
        return np.array([out for _ in range(len(X))], dtype=object)


class StructuredJsonExtractor:
    """Hybrid Regex/Entity + Per-Field TF-IDF Classifier for schema-validated JSON extraction."""

    def __init__(self, use_rules: bool = True) -> None:
        self.use_rules = use_rules
        self.schema_keys: list[str] = []
        self.field_kinds: dict[str, str] = {}
        self.field_known_values: dict[str, list[str]] = {}
        self.field_classifiers: dict[str, Any] = {}
        self.field_defaults: dict[str, Any] = {}
        self.classes_ = np.array(["json"])

    def fit(self, X: Any, y: Any) -> StructuredJsonExtractor:
        texts = [str(t or "") for t in X]
        objs = [try_parse_json_obj(v) or {} for v in y]
        keys: list[str] = []
        for o in objs:
            for k in o:
                if k not in keys:
                    keys.append(k)
        self.schema_keys = keys

        for k in keys:
            vals = [o.get(k) for o in objs]
            non_null = [v for v in vals if v is not None]
            self.field_kinds[k] = _infer_field_kind(k, non_null)
            self.field_defaults[k] = Counter(non_null).most_common(1)[0][0] if non_null else ""
            str_vals = [str(v) for v in non_null]
            self.field_known_values[k] = sorted(set(str_vals))

            if len(set(str_vals)) >= 2 and len(texts) >= 4:
                pipe = Pipeline(
                    [
                        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
                        ("clf", LogisticRegression(max_iter=1000, C=2.0)),
                    ]
                )
                pipe.fit(texts, [str(v if v is not None else self.field_defaults[k]) for v in vals])
                self.field_classifiers[k] = pipe
            else:
                self.field_classifiers[k] = None
        return self

    def predict_with_confidence(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        texts = [str(t or "") for t in X]
        preds: list[str] = []
        confs: list[float] = []

        for text in texts:
            obj: dict[str, Any] = {}
            field_confs: list[float] = []
            for k in self.schema_keys:
                kind = self.field_kinds[k]
                rule_hit = (
                    _extract_by_rule(text, kind, self.field_known_values[k])
                    if self.use_rules
                    else None
                )
                if rule_hit is not None:
                    val, c = rule_hit
                    obj[k] = val
                    field_confs.append(c)
                elif self.field_classifiers.get(k) is not None:
                    clf = self.field_classifiers[k]
                    pred_str = str(clf.predict([text])[0])
                    if hasattr(clf, "predict_proba"):
                        c = float(np.max(clf.predict_proba([text])[0]))
                    else:
                        c = 0.70
                    if kind == "amount":
                        try:
                            obj[k] = round(float(pred_str), 2)
                        except ValueError:
                            obj[k] = pred_str
                    else:
                        obj[k] = pred_str
                    field_confs.append(c)
                else:
                    obj[k] = self.field_defaults[k]
                    field_confs.append(0.50)

            preds.append(json.dumps(obj, sort_keys=True))
            confs.append(round(float(np.mean(field_confs)) if field_confs else 0.5, 4))

        return np.array(preds, dtype=object), np.array(confs, dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        preds, _ = self.predict_with_confidence(X)
        return preds


def evaluate_json_extraction(y_true: Any, y_pred: Any) -> tuple[float, float]:
    """Return (field_level_f1, exact_json_match_rate)."""
    true_objs = [try_parse_json_obj(v) or {} for v in y_true]
    pred_objs = [try_parse_json_obj(v) or {} for v in y_pred]
    if not true_objs:
        return 0.0, 0.0

    exact_hits = 0
    tp = 0
    total_true_fields = 0
    total_pred_fields = 0

    for t_obj, p_obj in zip(true_objs, pred_objs, strict=True):
        if t_obj == p_obj:
            exact_hits += 1
        total_true_fields += len(t_obj)
        total_pred_fields += len(p_obj)
        for k, tv in t_obj.items():
            if k in p_obj and str(p_obj[k]).strip().lower() == str(tv).strip().lower():
                tp += 1

    precision = tp / max(total_pred_fields, 1)
    recall = tp / max(total_true_fields, 1)
    field_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    exact_match = exact_hits / len(true_objs)
    return float(field_f1), float(exact_match)
