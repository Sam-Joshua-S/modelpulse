"use client";

import React, { useEffect, useState } from "react";
import {
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Download,
  Loader2,
  Sparkles,
  Trophy,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type DatasetDetail, type ModelDetail } from "@/lib/api";

interface StageTrainCompareProps {
  dataset: DatasetDetail | null;
  model: ModelDetail | null;
  busy: boolean;
  onTrain: (targetColumn: string) => Promise<void>;
  onNext: () => void;
}

const TASK_LABELS: Record<string, string> = {
  text_classification: "Text Classification",
  tabular_classification: "Tabular Classification",
  tabular_regression: "Tabular Regression",
  json_extraction: "Structured JSON Extraction",
};

export function StageTrainCompare({
  dataset,
  model,
  busy,
  onTrain,
  onNext,
}: StageTrainCompareProps) {
  const [target, setTarget] = useState<string>(
    dataset?.target_column || dataset?.columns[dataset.columns.length - 1] || ""
  );

  useEffect(() => {
    if (dataset) {
      setTarget(
        dataset.target_column || dataset.columns[dataset.columns.length - 1] || ""
      );
    }
  }, [dataset]);

  if (!dataset) {
    return (
      <div className="rounded-2xl bg-white border border-slate-200 p-10 text-center text-slate-500">
        Load or upload a dataset in Stage 1 first to train and benchmark models.
      </div>
    );
  }

  const verdictStyle =
    model?.verdict_level === "ship"
      ? {
          wrap: "bg-emerald-50 border-emerald-200 text-emerald-950",
          badge: "bg-emerald-600 text-white",
          icon: CheckCircle2,
          label: "SHIP IT",
        }
      : model?.verdict_level === "caution"
        ? {
            wrap: "bg-amber-50 border-amber-200 text-amber-950",
            badge: "bg-amber-500 text-white",
            icon: AlertTriangle,
            label: "CAUTION",
          }
        : {
            wrap: "bg-rose-50 border-rose-200 text-rose-950",
            badge: "bg-rose-600 text-white",
            icon: AlertOctagon,
            label: "BLOCKED",
          };

  const chartData =
    model?.candidates.map((c) => ({
      name: c.name.replace("TF-IDF + ", "").replace("Calibrated ", ""),
      score: Number((c.primary_metric * 100).toFixed(1)),
      secondary: Number((c.secondary_metric * 100).toFixed(1)),
      selected: c.selected,
      isBaseline: c.is_baseline,
    })) ?? [];

  const primaryColHeader =
    model?.task_type === "json_extraction"
      ? "Field-F1"
      : model?.task_type === "tabular_regression"
        ? "R²"
        : "Macro-F1";

  const secondaryColHeader =
    model?.task_type === "json_extraction"
      ? "Exact JSON"
      : model?.task_type === "tabular_regression"
        ? "MAE"
        : "Accuracy";

  return (
    <div className="space-y-6">
      {/* Configuration Bar */}
      <div className="rounded-2xl bg-white border border-slate-200/80 p-6 shadow-2xs flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div className="space-y-1.5 flex-1">
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            What should the model predict?
          </label>
          <div className="flex flex-wrap items-center gap-3">
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              className="rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm font-medium text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500 min-w-[220px]"
            >
              {dataset.columns.map((col) => (
                <option key={col} value={col}>
                  {col}
                </option>
              ))}
            </select>
            {dataset.task_type && (
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-xl bg-indigo-50 text-indigo-700 border border-indigo-100">
                <Sparkles className="h-3.5 w-3.5" />
                Auto-detected: {TASK_LABELS[dataset.task_type] || dataset.task_type}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500">
            Benchmarks CPU specialist models against a simple baseline on a frozen eval split — zero GPU required.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            disabled={busy || !target}
            onClick={() => void onTrain(target)}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-semibold shadow-xs transition disabled:opacity-60"
          >
            {busy ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Cpu className="h-4 w-4" />
            )}
            {model ? "Train New Version" : "Train & Benchmark"}
          </button>
          {model && (
            <button
              onClick={onNext}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold transition"
            >
              Open Playground
              <ArrowRight className="h-4 w-4" />
            </button>
          )}
        </div>
      </div>

      {/* Verdict + Benchmark Results */}
      {model && (
        <>
          <div
            className={`rounded-2xl border p-6 flex flex-col md:flex-row md:items-center justify-between gap-4 ${verdictStyle.wrap}`}
          >
            <div className="flex items-start gap-4">
              <div
                className={`px-2.5 py-1 rounded-lg text-[11px] font-bold tracking-wider shrink-0 mt-0.5 ${verdictStyle.badge}`}
              >
                {verdictStyle.label}
              </div>
              <div>
                <h3 className="text-base font-bold">{model.verdict_title}</h3>
                <p className="text-sm opacity-90 mt-1">{model.verdict_summary}</p>
              </div>
            </div>
            <div className="flex items-center gap-3 shrink-0 text-xs tabular-nums">
              <div className="px-3 py-2 rounded-xl bg-white/80 border border-black/5">
                <div className="text-[10px] uppercase text-slate-500">Frozen Eval</div>
                <div className="font-bold text-slate-900">{model.eval_rows} rows</div>
              </div>
              <div className="px-3 py-2 rounded-xl bg-white/80 border border-black/5">
                <div className="text-[10px] uppercase text-slate-500">Version</div>
                <div className="font-bold text-slate-900">v{model.version}</div>
              </div>
            </div>
          </div>

          {/* 1-Click GPU / LLM Fine-Tuning Export Bar */}
          <div className="rounded-2xl bg-slate-900 text-white p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 shadow-xs">
            <div>
              <div className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
                Graduate to GPU LLM Fine-Tuning (Zero Lock-In)
              </div>
              <p className="text-xs text-slate-300 mt-0.5">
                Export your cleaned train split + frozen eval JSONL + ready-to-run Unsloth/TRL script &amp; eval harness for Together, Fireworks, or Ollama.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {(["chat", "alpaca", "sharegpt"] as const).map((fmt) => (
                <a
                  key={fmt}
                  href={api.exportBundleUrl(dataset.id, fmt)}
                  className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-indigo-600 text-xs font-semibold text-white border border-slate-700 transition"
                >
                  <Download className="h-3.5 w-3.5" />
                  {fmt === "chat"
                    ? "Chat JSONL + Unsloth"
                    : fmt === "alpaca"
                      ? "Alpaca Bundle"
                      : "ShareGPT Bundle"}
                </a>
              ))}
            </div>
          </div>

          {/* Silent-Failure Warnings */}
          {model.warnings.length > 0 && (
            <div className="rounded-xl bg-amber-50/80 border border-amber-200 p-4 space-y-1.5">
              <div className="text-xs font-semibold uppercase tracking-wider text-amber-800 flex items-center gap-1.5">
                <AlertTriangle className="h-3.5 w-3.5" />
                Silent-Failure Guardrail Notices
              </div>
              {model.warnings.map((w, i) => (
                <p key={i} className="text-xs text-amber-900">
                  • {w}
                </p>
              ))}
            </div>
          )}

          {/* Candidate Leaderboard + Chart */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className="lg:col-span-7 rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs">
              <div className="flex items-center justify-between mb-4">
                <h4 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                  <Trophy className="h-4 w-4 text-indigo-600" />
                  Candidate Leaderboard (vs Baseline)
                </h4>
                <span className="text-xs text-slate-400">
                  {model.train_rows} train · {model.eval_rows} eval
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-slate-500 border-b border-slate-100">
                    <tr>
                      <th className="py-2 pr-3 font-semibold">Candidate</th>
                      <th className="py-2 px-3 font-semibold">{primaryColHeader}</th>
                      <th className="py-2 px-3 font-semibold">{secondaryColHeader}</th>
                      <th className="py-2 pl-3 font-semibold text-right">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {model.candidates.map((c) => (
                      <tr
                        key={c.name}
                        className={c.selected ? "bg-indigo-50/50" : ""}
                      >
                        <td className="py-3 pr-3">
                          <div className="font-semibold text-slate-900 flex items-center gap-2">
                            {c.name}
                            {c.selected && (
                              <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-indigo-600 text-white">
                                Winner
                              </span>
                            )}
                            {c.is_baseline && (
                              <span className="text-[10px] px-1.5 py-0.5 rounded-full bg-slate-200 text-slate-700">
                                Baseline
                              </span>
                            )}
                          </div>
                          <div className="text-[11px] text-slate-400">{c.family}</div>
                        </td>
                        <td className="py-3 px-3 font-semibold tabular-nums text-slate-900">
                          {model.task_type === "tabular_regression"
                            ? c.primary_metric.toFixed(3)
                            : `${(c.primary_metric * 100).toFixed(1)}%`}
                        </td>
                        <td className="py-3 px-3 tabular-nums text-slate-600">
                          {model.task_type === "tabular_regression"
                            ? c.secondary_metric.toFixed(2)
                            : `${(c.secondary_metric * 100).toFixed(1)}%`}
                        </td>
                        <td className="py-3 pl-3 text-right tabular-nums text-slate-600">
                          <span className="inline-flex items-center gap-1">
                            <Zap className="h-3 w-3 text-amber-500" />
                            {c.avg_latency_ms.toFixed(2)} ms
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lg:col-span-5 rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs flex flex-col">
              <h4 className="text-sm font-semibold text-slate-900 mb-1">
                Score Comparison (%)
              </h4>
              <p className="text-xs text-slate-500 mb-4">
                Winning model vs simple baseline on held-out eval
              </p>
              <div className="h-60 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={chartData}
                    margin={{ top: 8, right: 12, left: -16, bottom: 16 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis
                      dataKey="name"
                      tick={{ fontSize: 11, fill: "#64748b" }}
                      interval={0}
                      angle={-12}
                      textAnchor="end"
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fontSize: 11, fill: "#64748b" }}
                    />
                    <Tooltip
                      formatter={(val: number) => [`${val}%`, "Score"]}
                      contentStyle={{
                        borderRadius: "12px",
                        borderColor: "#e2e8f0",
                        fontSize: "12px",
                      }}
                    />
                    <Bar dataKey="score" radius={[8, 8, 0, 0]} maxBarSize={44}>
                      {chartData.map((entry, idx) => (
                        <Cell
                          key={idx}
                          fill={
                            entry.selected
                              ? "#4f46e5"
                              : entry.isBaseline
                                ? "#cbd5e1"
                                : "#818cf8"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Error Gallery */}
          <div className="rounded-2xl bg-white border border-slate-200/80 p-6 shadow-2xs">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h4 className="text-sm font-semibold text-slate-900">
                  Eval Error Gallery ({model.error_gallery.length} mistakes shown)
                </h4>
                <p className="text-xs text-slate-500">
                  Inspect exact held-out rows where the winning model disagreed with the ground truth.
                </p>
              </div>
            </div>

            {model.error_gallery.length === 0 ? (
              <div className="rounded-xl bg-emerald-50/60 border border-emerald-100 p-4 text-sm text-emerald-800 flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                Zero misclassifications on the frozen held-out evaluation split.
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
                {model.error_gallery.slice(0, 6).map((err) => (
                  <div
                    key={err.row_index}
                    className="rounded-xl border border-slate-200/90 p-3.5 bg-slate-50/40 flex flex-col justify-between gap-2.5"
                  >
                    <p className="text-xs text-slate-700 line-clamp-3 leading-relaxed">
                      &ldquo;{err.input_preview}&rdquo;
                    </p>
                    <div className="flex items-center justify-between text-[11px] pt-2 border-t border-slate-200/70">
                      <div>
                        <span className="text-slate-400">True: </span>
                        <span className="font-semibold text-emerald-700">
                          {err.true_label}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-400">Pred: </span>
                        <span className="font-semibold text-rose-600">
                          {err.predicted_label}
                        </span>
                        <span className="ml-1 text-slate-400 tabular-nums">
                          ({Math.round(err.confidence * 100)}%)
                        </span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
