"use client";

import React from "react";
import {
  CheckCircle2,
  Download,
  ExternalLink,
  GitBranch,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import { api, type ModelDetail } from "@/lib/api";

interface StageLineageReportProps {
  models: ModelDetail[];
  activeModel: ModelDetail | null;
  onActivate: (modelId: string) => Promise<void>;
}

export function StageLineageReport({
  models,
  activeModel,
  onActivate,
}: StageLineageReportProps) {
  if (models.length === 0) {
    return (
      <div className="rounded-2xl bg-white border border-slate-200 p-10 text-center text-slate-500">
        No model versions trained for this dataset yet.
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Shareable Report Hero */}
      {activeModel && (
        <div className="rounded-2xl bg-gradient-to-r from-indigo-600 to-violet-600 text-white p-6 shadow-sm flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-100">
              <Sparkles className="h-3.5 w-3.5" />
              Shareable Executive &amp; Telemetry Report
            </div>
            <h3 className="text-lg font-bold">
              {activeModel.name} — v{activeModel.version} ({activeModel.best_candidate})
            </h3>
            <p className="text-xs text-indigo-100 max-w-2xl">
              Exports a standalone HTML brief with baseline verdict, candidate benchmark, live drift status, cost savings, and error gallery — ready to share with founders or stakeholders.
            </p>
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            <a
              href={api.reportUrl(activeModel.id)}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white text-indigo-700 hover:bg-indigo-50 text-xs font-semibold shadow-xs transition"
            >
              <ExternalLink className="h-3.5 w-3.5" />
              Open HTML Report
            </a>
            <a
              href={api.reportUrl(activeModel.id)}
              download={`modelpulse-${activeModel.id}-v${activeModel.version}.html`}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-500/40 hover:bg-indigo-500/60 border border-white/20 text-white text-xs font-semibold transition"
            >
              <Download className="h-3.5 w-3.5" />
              Download HTML
            </a>
          </div>
        </div>
      )}

      {/* Version Timeline */}
      <div className="rounded-2xl bg-white border border-slate-200/80 p-6 shadow-2xs">
        <div className="flex items-center gap-2 mb-5">
          <GitBranch className="h-4.5 w-4.5 text-indigo-600" />
          <h4 className="text-sm font-semibold text-slate-900">
            Model Version Lineage ({models.length} version{models.length === 1 ? "" : "s"})
          </h4>
        </div>

        <div className="space-y-3">
          {models.map((m) => {
            const metricKey =
              m.task_type === "tabular_regression" ? "r2" : "macro_f1";
            const metricVal = m.best_metrics[metricKey] ?? 0;
            return (
              <div
                key={m.id}
                className={`rounded-xl border p-4 flex flex-col md:flex-row md:items-center justify-between gap-4 transition ${
                  m.active
                    ? "border-indigo-300 bg-indigo-50/40"
                    : "border-slate-200 bg-white"
                }`}
              >
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-bold text-slate-900">
                      v{m.version} · {m.best_candidate}
                    </span>
                    {m.active && (
                      <span className="inline-flex items-center gap-1 text-[10px] font-bold uppercase px-2 py-0.5 rounded-full bg-emerald-100 text-emerald-800 border border-emerald-200">
                        <CheckCircle2 className="h-3 w-3" />
                        Active
                      </span>
                    )}
                    {m.corrections_used > 0 && (
                      <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-indigo-100 text-indigo-700">
                        +{m.corrections_used} human corrections
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-slate-500 tabular-nums">
                    {metricKey.toUpperCase()}:{" "}
                    <strong className="text-slate-800">
                      {metricKey === "r2"
                        ? metricVal.toFixed(3)
                        : `${(metricVal * 100).toFixed(1)}%`}
                    </strong>{" "}
                    · Train: {m.train_rows} rows · Frozen Eval: {m.eval_rows} rows ·
                    Verdict:{" "}
                    <span className="uppercase font-semibold">{m.verdict_level}</span>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  <a
                    href={api.reportUrl(m.id)}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 text-xs font-semibold text-slate-700 transition"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Report
                  </a>
                  {!m.active && (
                    <button
                      onClick={() => void onActivate(m.id)}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold transition"
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      Promote / Rollback
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
