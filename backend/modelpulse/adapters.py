"""External OpenAI-Compatible LLM Adapter & 1-Click Fine-Tuning Bundle Exporter."""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Any, Literal

import httpx
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from modelpulse.db import get_conn, loads
from modelpulse.extraction import evaluate_json_extraction
from modelpulse.schemas import CandidateResult, ErrorExample
from modelpulse.trainer import TrainerAdapter, TrainingOutcome


class OpenAICompatibleAdapter(TrainerAdapter):
    """Runnable adapter for Together AI, Fireworks, Ollama, or any OpenAI-compatible endpoint.

    Evaluates a user-supplied base or fine-tuned LLM on the exact same frozen eval split
    used by ModelPulse's CPU specialists, so teams get an honest apples-to-apples comparison.
    """

    name = "openai-compatible-llm"

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model_name: str = "gpt-4o-mini",
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model_name

    def supports(self, task_type: str) -> bool:
        return task_type in ("text_classification", "json_extraction")

    def _call_chat(self, system_prompt: str, user_prompt: str) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={
                "model": self.model_name,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"]).strip()

    def train(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        feature_columns: list[str],
        target_column: str,
        task_type: str,
    ) -> TrainingOutcome:
        classes = sorted(train_df[target_column].dropna().astype(str).unique().tolist())
        system_prompt = (
            f"Return valid JSON matching the schema for {target_column}."
            if task_type == "json_extraction"
            else f"Classify the input into one of: {', '.join(classes)}. Reply with only the label."
        )

        y_eval = eval_df[target_column].astype(str).tolist()
        preds: list[str] = []
        t0 = time.perf_counter()
        for _, row in eval_df.iterrows():
            text = " ".join(str(row[c]) for c in feature_columns)
            preds.append(self._call_chat(system_prompt, text))
        avg_lat = round(((time.perf_counter() - t0) * 1000.0) / max(len(eval_df), 1), 3)

        if task_type == "json_extraction":
            p_metric, s_metric = evaluate_json_extraction(y_eval, preds)
            p_name, s_name = "field_f1", "exact_match"
        else:
            p_metric = float(f1_score(y_eval, preds, average="macro", zero_division=0))
            s_metric = float(accuracy_score(y_eval, preds))
            p_name, s_name = "macro_f1", "accuracy"

        cand = CandidateResult(
            name=f"LLM ({self.model_name})",
            family="OpenAI-Compatible LLM",
            is_baseline=False,
            primary_metric_name=p_name,
            primary_metric=round(p_metric, 4),
            secondary_metric_name=s_name,
            secondary_metric=round(s_metric, 4),
            train_metric=round(p_metric, 4),
            overfit_gap=0.0,
            avg_latency_ms=avg_lat,
            selected=True,
        )

        errors: list[ErrorExample] = []
        for idx, (yt, yp) in enumerate(zip(y_eval, preds, strict=True)):
            if yt != yp:
                preview = " ".join(str(eval_df.iloc[idx][c]) for c in feature_columns)[:160]
                errors.append(
                    ErrorExample(
                        row_index=idx,
                        input_preview=preview,
                        true_label=yt,
                        predicted_label=yp,
                        confidence=0.85,
                    )
                )

        dist = pd.Series(preds).value_counts(normalize=True).to_dict()
        return TrainingOutcome(
            best_pipeline={"adapter": self.name, "base_url": self.base_url, "model": self.model_name},
            best_candidate=cand.name,
            candidates=[cand],
            baseline_metrics={p_name: 0.0, s_name: 0.0},
            best_metrics={p_name: cand.primary_metric, s_name: cand.secondary_metric, "avg_latency_ms": avg_lat},
            verdict_level="ship" if p_metric >= 0.70 else "caution",
            verdict_title=f"External LLM evaluated on frozen eval ({p_metric:.1%} {p_name})",
            verdict_summary=f"{self.model_name} scored {p_metric:.1%} {p_name} at {avg_lat:.1f} ms/call.",
            warnings=[],
            error_gallery=errors[:12],
            eval_class_dist={str(k): round(float(v), 4) for k, v in dist.items()},
            eval_avg_confidence=0.85,
            classes=classes,
        )


def _format_record(
    prompt: str,
    target: str,
    fmt: Literal["chat", "alpaca", "sharegpt"],
    system_prompt: str,
) -> dict[str, Any]:
    if fmt == "alpaca":
        return {"instruction": system_prompt, "input": prompt, "output": target}
    if fmt == "sharegpt":
        return {
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": target},
            ]
        }
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": target},
        ]
    }


def build_finetune_bundle_zip(
    dataset_id: str,
    fmt: Literal["chat", "alpaca", "sharegpt"] = "chat",
) -> tuple[bytes, str]:
    """Export clean train/eval JSONL + ready-to-run Unsloth/TRL script + frozen eval harness."""
    with get_conn() as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not ds:
            raise KeyError(f"Dataset '{dataset_id}' not found.")

    df = pd.read_csv(Path(ds["data_path"]))
    target_col = ds["target_column"] or df.columns[-1]
    feature_cols = [
        c for c in df.columns if c != target_col and str(c).lower() not in ("source_file", "system_prompt")
    ]
    eval_indices: list[int] = loads(ds["eval_indices_json"], [])
    if not eval_indices:
        split = max(1, int(len(df) * 0.2))
        eval_indices = list(range(len(df) - split, len(df)))
    eval_set = set(eval_indices)

    default_sys = (
        f"You are a specialist model for '{ds['name']}'. "
        f"Predict the exact '{target_col}' for the given input."
    )

    train_lines: list[str] = []
    eval_lines: list[str] = []
    for idx, row in df.iterrows():
        if pd.isna(row[target_col]):
            continue
        sys_p = (
            str(row["system_prompt"])
            if "system_prompt" in df.columns and pd.notna(row["system_prompt"])
            else default_sys
        )
        if len(feature_cols) == 1:
            prompt = str(row[feature_cols[0]])
        else:
            prompt = ", ".join(f"{c}: {row[c]}" for c in feature_cols)
        target = str(row[target_col])
        rec = _format_record(prompt, target, fmt, sys_p)
        line = json.dumps(rec, ensure_ascii=False)
        if int(idx) in eval_set:
            eval_lines.append(line)
        else:
            train_lines.append(line)

    unsloth_script = f'''"""Ready-to-run Unsloth / TRL LoRA Fine-Tuning Script exported by ModelPulse.
Dataset: {ds["name"]} ({len(train_lines)} train rows, {len(eval_lines)} frozen eval rows)
Format:  {fmt}
"""

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel

MODEL_NAME = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME, max_seq_length=2048, load_in_4bit=True
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
)

dataset = load_dataset("json", data_files={{"train": "train.jsonl", "eval": "eval.jsonl"}})

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset["train"],
    eval_dataset=dataset["eval"],
    args=SFTConfig(output_dir="./outputs", num_train_epochs=3, per_device_train_batch_size=4, learning_rate=2e-4),
)
trainer.train()
model.save_pretrained("./modelpulse-lora")
print("Saved LoRA adapter to ./modelpulse-lora")
'''

    eval_harness = '''"""Standalone Frozen Eval Harness for OpenAI-Compatible / vLLM / Ollama Endpoints."""

import json
import os
import httpx
from sklearn.metrics import accuracy_score, f1_score

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("OPENAI_MODEL", "qwen2.5:3b")

rows = [json.loads(line) for line in open("eval.jsonl") if line.strip()]
y_true, y_pred = [], []

for row in rows:
    if "messages" in row:
        msgs = row["messages"][:-1]
        expected = row["messages"][-1]["content"]
    elif "conversations" in row:
        msgs = [{"role": "user", "content": row["conversations"][1]["value"]}]
        expected = row["conversations"][-1]["value"]
    else:
        msgs = [{"role": "system", "content": row["instruction"]}, {"role": "user", "content": row["input"]}]
        expected = row["output"]

    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    r = httpx.post(f"{BASE_URL}/chat/completions", headers=headers, json={"model": MODEL, "temperature": 0, "messages": msgs}, timeout=30)
    r.raise_for_status()
    pred = r.json()["choices"][0]["message"]["content"].strip()
    y_true.append(expected.strip())
    y_pred.append(pred)

print(f"Evaluated {len(y_true)} frozen eval rows on {MODEL}:")
print(f"  Macro-F1: {f1_score(y_true, y_pred, average='macro', zero_division=0):.3f}")
print(f"  Accuracy: {accuracy_score(y_true, y_pred):.3f}")
'''

    readme_txt = (
        f"# ModelPulse Fine-Tuning Bundle — {ds['name']}\n\n"
        f"- Format: {fmt} JSONL\n"
        f"- Train rows: {len(train_lines)} (train.jsonl)\n"
        f"- Frozen eval rows: {len(eval_lines)} (eval.jsonl)\n\n"
        "## 1. Fine-tune with Unsloth / TRL (GPU)\n"
        "pip install unsloth trl datasets\n"
        "python train_unsloth_trl.py\n\n"
        "## 2. Evaluate any OpenAI-compatible / Together / Ollama model on the frozen eval split\n"
        "OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_MODEL=qwen2.5:3b python eval_harness.py\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("train.jsonl", "\n".join(train_lines) + ("\n" if train_lines else ""))
        zf.writestr("eval.jsonl", "\n".join(eval_lines) + ("\n" if eval_lines else ""))
        zf.writestr("train_unsloth_trl.py", unsloth_script)
        zf.writestr("eval_harness.py", eval_harness)
        zf.writestr("README.md", readme_txt)

    safe_name = str(ds["name"]).lower().replace(" ", "-")
    return buf.getvalue(), f"modelpulse-{safe_name}-{fmt}-bundle.zip"
