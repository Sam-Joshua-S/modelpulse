"use client";

import React, { useState } from "react";
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  DollarSign,
  Edit3,
  Loader2,
  RefreshCw,
  RotateCcw,
  Sparkles,
  TrendingDown,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  ModelDetail,
  RetrainResponse,
  TelemetrySummary,
} from "@/lib/api";

interface StageTelemetryHeartbeatProps {
  model: ModelDetail | null;
  telemetry: TelemetrySummary | null;
  retrainResult: RetrainResponse | null;
  busy: boolean;
  onRefresh: () => Promise<void>;
  onFeedback: (
    eventId: string,
    status: "correct" | "corrected",
    correctedLabel?: string
  ) => Promise<void>;
  onRetrain: () => Promise<void>;
  onActivate: (modelId: string) => Promise<void>;
}

export function StageTelemetryHeartbeat({
  model,
  telemetry,
  retrainResult,
  busy,
  onRefresh,
  onFeedback,
  onRetrain,
  onActivate,
}: StageTelemetryHeartbeatProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [labelDraft, setLabelDraft] = useState<string>("");

  if (!model || !telemetry) {
    return (
      <div className="rounded-2xl bg-white border border-slate-200 p-10 text-center text-slate-500">
        Train a model and run predictions to monitor live Model Heartbeat telemetry.
      </div>
    );
  }

  const knownClasses = Array.from(
    new Set([
      ...Object.keys(model.eval_class_dist),
      ...Object.keys(telemetry.live_distribution),
    ])
  );

  const driftChip =
    telemetry.drift_status === "retrain_recommended"
      ? {
          label: "Retrain Recommended",
          cls: "bg-rose-100 text-rose-800 border-rose-200",
          banner: "bg-rose-50 border-rose-200 text-rose-950",
        }
      : telemetry.drift_status === "watch"
        ? {
            label: "Watch Drift",
            cls: "bg-amber-100 text-amber-800 border-amber-200",
            banner: "bg-amber-50 border-amber-200 text-amber-950",
          }
        : {
            label: "Healthy",
            cls: "bg-emerald-100 text-emerald-800 border-emerald-200",
            banner: "bg-emerald-50 border-emerald-200 text-emerald-950",
          };

  const tsData = telemetry.timeseries.map((b) => ({
    bucket: b.bucket,
    confidence: Number((b.avg_confidence * 100).toFixed(1)),
    latency: Number(b.avg_latency_ms.toFixed(2)),
  }));

  const distData = knownClasses.map((cls) => ({
    name: cls,
    Eval: Number(((telemetry.eval_distribution[cls] ?? 0) * 100).toFixed(1)),
    Live: Number(((telemetry.live_distribution[cls] ?? 0) * 100).toFixed(1)),
  }));

  const handleSaveFix = async (eventId: string) => {
    if (!labelDraft.trim()) return;
    await onFeedback(eventId, "corrected", labelDraft.trim());
    setEditingId(null);
    setLabelDraft("");
  };

  return (
    <div className="space-y-6">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="rounded-2xl bg-white border border-slate-200/80 p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Total Predictions</span>
            <Activity className="h-4 w-4 text-indigo-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-1.5 tabular-nums">
            {telemetry.total_requests}
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5">
            {telemetry.verified_count} human-verified
          </div>
        </div>

        <div className="rounded-2xl bg-white border border-slate-200/80 p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>p95 Latency</span>
            <Zap className="h-4 w-4 text-amber-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-1.5 tabular-nums">
            {telemetry.p95_latency_ms.toFixed(2)} ms
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5 tabular-nums">
            p50: {telemetry.p50_latency_ms.toFixed(2)} ms (CPU)
          </div>
        </div>

        <div className="rounded-2xl bg-white border border-slate-200/80 p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Live Confidence</span>
            <TrendingDown className="h-4 w-4 text-sky-500" />
          </div>
          <div className="text-2xl font-bold text-slate-900 mt-1.5 tabular-nums">
            {(telemetry.avg_live_confidence * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-500 mt-0.5 tabular-nums">
            Eval: {(telemetry.eval_avg_confidence * 100).toFixed(1)}% (
            {telemetry.confidence_delta >= 0 ? "+" : ""}
            {(telemetry.confidence_delta * 100).toFixed(1)} pts)
          </div>
        </div>

        <div className="rounded-2xl bg-white border border-slate-200/80 p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Drift Status</span>
            <AlertTriangle className="h-4 w-4 text-rose-500" />
          </div>
          <div className="mt-2">
            <span
              className={`inline-flex text-xs font-bold px-2.5 py-1 rounded-full border ${driftChip.cls}`}
            >
              {driftChip.label}
            </span>
          </div>
          <div className="text-[11px] text-slate-400 mt-1.5 tabular-nums">
            Class shift: {(telemetry.distribution_shift * 100).toFixed(0)}%
          </div>
        </div>

        <div className="rounded-2xl bg-white border border-slate-200/80 p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span>Saved vs Frontier LLM</span>
            <DollarSign className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="text-2xl font-bold text-emerald-700 mt-1.5 tabular-nums">
            ${telemetry.estimated_cost_saved_usd.toFixed(4)}
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5">
            ~99.8% cheaper per call
          </div>
        </div>
      </div>

      {/* Drift Diagnosis + Retrain CTA Banner */}
      <div
        className={`rounded-2xl border p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 ${driftChip.banner}`}
      >
        <div className="space-y-1">
          <div className="text-sm font-bold flex items-center gap-2">
            <Sparkles className="h-4 w-4" />
            Model Heartbeat Diagnosis (v{model.version})
          </div>
          <p className="text-sm opacity-90">{telemetry.drift_reason}</p>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
          <button
            onClick={() => void onRefresh()}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/90 hover:bg-white border border-black/10 text-xs font-semibold text-slate-800 transition"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            disabled={busy}
            onClick={() => void onRetrain()}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-xs transition disabled:opacity-60"
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Retrain v{model.version + 1} with {telemetry.pending_corrections}{" "}
            Correction{telemetry.pending_corrections === 1 ? "" : "s"}
          </button>
        </div>
      </div>

      {/* Side-by-Side v1 vs v2 Retrain Delta Card */}
      {retrainResult && (
        <div className="rounded-2xl bg-indigo-950 text-white p-5 shadow-md flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="text-xs font-semibold uppercase tracking-wider text-indigo-300">
              Retrain Complete · Same Frozen Eval Set ({retrainResult.new_model.eval_rows} rows)
            </div>
            <div className="text-base font-bold">
              v{retrainResult.previous_model.version} → v
              {retrainResult.new_model.version}:{" "}
              <span
                className={
                  retrainResult.improved ? "text-emerald-400" : "text-amber-300"
                }
              >
                {retrainResult.metric_delta >= 0 ? "+" : ""}
                {(retrainResult.metric_delta * 100).toFixed(1)} pts (
                {retrainResult.metric_name})
              </span>
            </div>
            <p className="text-xs text-indigo-200">{retrainResult.summary}</p>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={() => void onActivate(retrainResult.previous_model.id)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-white/10 hover:bg-white/20 text-xs font-semibold text-white transition"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Rollback to v{retrainResult.previous_model.version}
            </button>
            <button
              onClick={() => void onActivate(retrainResult.new_model.id)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-500 hover:bg-emerald-600 text-xs font-semibold text-white transition"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              Keep v{retrainResult.new_model.version} Active
            </button>
          </div>
        </div>
      )}

      {/* Charts Row */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs">
          <h4 className="text-sm font-semibold text-slate-900">
            Live Confidence Trend (%)
          </h4>
          <p className="text-xs text-slate-500 mb-4">
            Average prediction confidence across request windows
          </p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={tsData}
                margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
              >
                <defs>
                  <linearGradient id="confFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#4f46e5" stopOpacity={0.25} />
                    <stop offset="95%" stopColor="#4f46e5" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: "12px",
                    borderColor: "#e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="confidence"
                  name="Confidence %"
                  stroke="#4f46e5"
                  strokeWidth={2.5}
                  fill="url(#confFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs">
          <h4 className="text-sm font-semibold text-slate-900">
            Eval vs Live Class Distribution Drift (%)
          </h4>
          <p className="text-xs text-slate-500 mb-4">
            Spots when production traffic shifts away from training expectations
          </p>
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={distData}
                margin={{ top: 8, right: 12, left: -16, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: "#64748b" }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: "#64748b" }} />
                <Tooltip
                  contentStyle={{
                    borderRadius: "12px",
                    borderColor: "#e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Eval" fill="#cbd5e1" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Live" fill="#4f46e5" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Live Inference Trace Table */}
      <div className="rounded-2xl bg-white border border-slate-200/80 shadow-2xs overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-100 flex items-center justify-between">
          <div>
            <h4 className="text-sm font-semibold text-slate-900">
              Live Inference Trace &amp; Human-in-the-Loop Feedback
            </h4>
            <p className="text-xs text-slate-500">
              Confirm or correct predictions inline — corrections feed directly into v{model.version + 1}.
            </p>
          </div>
          {telemetry.human_verified_accuracy !== null && (
            <span className="text-xs font-semibold px-3 py-1 rounded-full bg-slate-100 text-slate-700 tabular-nums">
              Human-Verified Accuracy:{" "}
              {(telemetry.human_verified_accuracy * 100).toFixed(0)}%
            </span>
          )}
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 border-b border-slate-100">
              <tr>
                <th className="px-5 py-3 font-semibold">Input Preview</th>
                <th className="px-4 py-3 font-semibold">Prediction</th>
                <th className="px-4 py-3 font-semibold">Confidence</th>
                <th className="px-4 py-3 font-semibold">Latency</th>
                <th className="px-5 py-3 font-semibold text-right">Human Feedback</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {telemetry.recent_events.slice(0, 15).map((ev) => (
                <tr key={ev.id} className="hover:bg-slate-50/70">
                  <td className="px-5 py-3 text-slate-700 max-w-md truncate">
                    {ev.input_preview}
                  </td>
                  <td className="px-4 py-3 font-semibold text-slate-900">
                    {ev.prediction}
                    {ev.corrected_label && (
                      <span className="ml-1.5 text-[10px] font-semibold px-1.5 py-0.5 rounded bg-rose-100 text-rose-700">
                        → {ev.corrected_label}
                      </span>
                    )}
                  </td>
                  <td className="px-4 py-3 tabular-nums">
                    <span
                      className={`font-semibold ${
                        ev.confidence < 0.55
                          ? "text-rose-600"
                          : ev.confidence < 0.75
                            ? "text-amber-600"
                            : "text-emerald-700"
                      }`}
                    >
                      {(ev.confidence * 100).toFixed(0)}%
                    </span>
                  </td>
                  <td className="px-4 py-3 tabular-nums text-slate-500">
                    {ev.latency_ms.toFixed(2)} ms
                  </td>
                  <td className="px-5 py-3 text-right whitespace-nowrap">
                    {editingId === ev.id ? (
                      <div className="inline-flex items-center gap-1.5">
                        {knownClasses.length > 0 ? (
                          <select
                            value={labelDraft}
                            onChange={(e) => setLabelDraft(e.target.value)}
                            className="rounded-lg border border-slate-300 px-2 py-1 text-xs"
                          >
                            <option value="">Pick true label...</option>
                            {knownClasses.map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                        ) : (
                          <input
                            value={labelDraft}
                            onChange={(e) => setLabelDraft(e.target.value)}
                            placeholder="True label"
                            className="rounded-lg border border-slate-300 px-2 py-1 text-xs w-28"
                          />
                        )}
                        <button
                          onClick={() => void handleSaveFix(ev.id)}
                          className="px-2 py-1 rounded-lg bg-indigo-600 text-white font-semibold"
                        >
                          Save
                        </button>
                      </div>
                    ) : ev.feedback_status === "correct" ? (
                      <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                        <CheckCircle2 className="h-3.5 w-3.5" />
                        Verified
                      </span>
                    ) : ev.feedback_status === "corrected" ? (
                      <span className="inline-flex items-center gap-1 text-indigo-700 font-semibold">
                        <Edit3 className="h-3.5 w-3.5" />
                        Fixed ({ev.corrected_label})
                      </span>
                    ) : (
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          onClick={() => void onFeedback(ev.id, "correct")}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 text-emerald-800 font-semibold transition"
                        >
                          <Check className="h-3 w-3" />
                          Correct
                        </button>
                        <button
                          onClick={() => {
                            setEditingId(ev.id);
                            setLabelDraft(knownClasses[0] ?? "");
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-slate-200 bg-white hover:bg-slate-100 text-slate-700 font-semibold transition"
                        >
                          <Edit3 className="h-3 w-3" />
                          Fix Label
                        </button>
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
