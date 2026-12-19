"use client";

import React, { useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileSpreadsheet,
  Info,
  Loader2,
  ShieldAlert,
  Sparkles,
  Tags,
  UploadCloud,
  Wand2,
} from "lucide-react";
import type { DatasetDetail } from "@/lib/api";
import { AutoLabelStudio } from "@/components/AutoLabelStudio";

interface StageDropInspectProps {
  dataset: DatasetDetail | null;
  busy: boolean;
  onUpload: (file: File) => Promise<void>;
  onLoadSample: (sampleId: string) => Promise<void>;
  onClean: (datasetId: string) => Promise<void>;
  onLabelsSaved: (updated: DatasetDetail) => void;
  onNext: () => void;
}

const FORMAT_BADGES = [
  "CSV",
  "XLSX",
  "PDF (OCR)",
  "DOCX",
  "OpenAI JSONL",
  "PNG/JPG",
  "TXT",
  "ZIP",
];

const SAMPLES = [
  {
    id: "saas-support-tickets",
    title: "SaaS Support Tickets",
    badge: "Text · 5 queues",
    badgeCls: "bg-indigo-50 text-indigo-700",
    desc: "124 tickets with duplicates & a label conflict to test Data Health.",
  },
  {
    id: "openai-4o-mini-migration",
    title: "OpenAI 4o-mini Migration",
    badge: "Chat JSONL",
    badgeCls: "bg-violet-50 text-violet-700",
    desc: "96 OpenAI fine-tune Chat-JSONL rows auto-flattened to replace 4o-mini.",
  },
  {
    id: "unlabeled-customer-feedback",
    title: "Unlabeled Raw Notes",
    badge: "Auto-Label Studio",
    badgeCls: "bg-amber-50 text-amber-800",
    desc: "36 raw unlabeled customer notes — bootstrap labels with 1–9 hotkeys.",
  },
  {
    id: "invoice-json-extraction",
    title: "Invoice JSON Extraction",
    badge: "Structured JSON",
    badgeCls: "bg-sky-50 text-sky-700",
    desc: "60 invoice snippets → schema JSON (vendor, amount, currency, category).",
  },
  {
    id: "startup-churn-signals",
    title: "Startup Churn Signals",
    badge: "Tabular · 3 risks",
    badgeCls: "bg-emerald-50 text-emerald-700",
    desc: "154 B2B SaaS accounts with spend, logins, NPS & churn risk.",
  },
];

export function StageDropInspect({
  dataset,
  busy,
  onUpload,
  onLoadSample,
  onClean,
  onLabelsSaved,
  onNext,
}: StageDropInspectProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [showLabeler, setShowLabeler] = useState(false);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    await onUpload(files[0]);
  };

  const health = dataset?.health;
  const score = health?.score ?? 0;
  const radius = 42;
  const circumference = 2 * Math.PI * radius;
  const strokeOffset = circumference * (1 - score / 100);
  const scoreColor =
    score >= 85
      ? "text-emerald-600 stroke-emerald-500"
      : score >= 65
        ? "text-amber-600 stroke-amber-500"
        : "text-rose-600 stroke-rose-500";

  const needsLabeling = Boolean(health?.needs_labeling);

  return (
    <div className="space-y-6">
      {/* Top Upload + Sample Cards */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFiles(e.dataTransfer.files);
          }}
          onClick={() => inputRef.current?.click()}
          className={`lg:col-span-6 rounded-2xl border-2 border-dashed p-6 transition-all cursor-pointer flex flex-col justify-between bg-white ${
            dragging
              ? "border-indigo-500 bg-indigo-50/40 shadow-md"
              : "border-slate-200 hover:border-indigo-400 hover:bg-slate-50/60"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            className="hidden"
            accept=".csv,.tsv,.xlsx,.xls,.json,.jsonl,.parquet,.txt,.md,.pdf,.docx,.png,.jpg,.jpeg,.webp,.zip"
            onChange={(e) => void handleFiles(e.target.files)}
          />
          <div className="flex items-start gap-4">
            <div className="h-12 w-12 rounded-2xl bg-indigo-50 text-indigo-600 border border-indigo-100 flex items-center justify-center shrink-0">
              {busy ? (
                <Loader2 className="h-6 w-6 animate-spin" />
              ) : (
                <UploadCloud className="h-6 w-6" />
              )}
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Drop any labeled or unlabeled business file
              </h2>
              <p className="text-sm text-slate-500 mt-1">
                Upload spreadsheets,{" "}
                <span className="font-medium text-slate-700">
                  OpenAI fine-tune Chat-JSONL
                </span>
                , raw PDFs/DOCX/images (OCR), or a labeled/unlabeled{" "}
                <code className="text-xs bg-slate-100 px-1 py-0.5 rounded">.zip</code>.
              </p>
            </div>
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
              {FORMAT_BADGES.map((fmt) => (
                <span
                  key={fmt}
                  className="text-[11px] font-semibold px-2 py-0.5 rounded-lg bg-slate-100 text-slate-600 border border-slate-200/70"
                >
                  {fmt}
                </span>
              ))}
            </div>
            <span className="text-xs font-medium text-indigo-600">
              Click or drag file →
            </span>
          </div>
        </div>

        {/* One-Click Sample Datasets */}
        <div className="lg:col-span-6 rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-indigo-600 mb-3">
            <Sparkles className="h-3.5 w-3.5" />
            10-Second Sample Datasets &amp; Migration Kits
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {SAMPLES.map((s) => (
              <button
                key={s.id}
                disabled={busy}
                onClick={() => {
                  setShowLabeler(false);
                  void onLoadSample(s.id);
                }}
                className="text-left p-3 rounded-xl border border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/30 transition group disabled:opacity-60"
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="text-xs font-semibold text-slate-900 group-hover:text-indigo-700 truncate">
                    {s.title}
                  </span>
                  <span
                    className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full shrink-0 ${s.badgeCls}`}
                  >
                    {s.badge}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 mt-1 line-clamp-2">
                  {s.desc}
                </p>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Auto-Label Studio when dataset is unlabeled OR toggled */}
      {dataset && (needsLabeling || showLabeler) && (
        <AutoLabelStudio
          dataset={dataset}
          onLabelsSaved={(updated) => {
            setShowLabeler(false);
            onLabelsSaved(updated);
          }}
        />
      )}

      {/* Data Health Card */}
      {dataset && health && (
        <div className="rounded-2xl bg-white border border-slate-200/80 shadow-2xs overflow-hidden">
          <div className="p-6 border-b border-slate-100 flex flex-col md:flex-row md:items-center justify-between gap-5">
            <div className="flex items-center gap-5">
              <div className="relative h-24 w-24 shrink-0 flex items-center justify-center">
                <svg className="h-24 w-24 -rotate-90" viewBox="0 0 100 100">
                  <circle
                    cx="50"
                    cy="50"
                    r={radius}
                    fill="none"
                    stroke="#f1f5f9"
                    strokeWidth="8"
                  />
                  <circle
                    cx="50"
                    cy="50"
                    r={radius}
                    fill="none"
                    strokeWidth="8"
                    strokeLinecap="round"
                    strokeDasharray={circumference}
                    strokeDashoffset={strokeOffset}
                    className={scoreColor}
                  />
                </svg>
                <div className="absolute inset-0 flex flex-col items-center justify-center">
                  <span
                    className={`text-2xl font-bold tabular-nums ${scoreColor.split(" ")[0]}`}
                  >
                    {score}
                  </span>
                  <span className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                    Health
                  </span>
                </div>
              </div>

              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-lg font-semibold text-slate-900">
                    {dataset.name}
                  </h3>
                  <span className="text-xs font-medium px-2 py-0.5 rounded-md bg-slate-100 text-slate-600">
                    {dataset.filename}
                  </span>
                  {dataset.is_cleaned && (
                    <span className="inline-flex items-center gap-1 text-xs font-semibold px-2.5 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Cleaned
                    </span>
                  )}
                </div>
                <p className="text-sm text-slate-500 mt-1">
                  {health.row_count} rows · {health.column_count} columns ·
                  Suggested target:{" "}
                  <span className="font-semibold text-slate-800">
                    {health.suggested_target ?? "Unlabeled (use Auto-Label Studio)"}
                  </span>
                </p>

                <div className="flex flex-wrap gap-2 mt-3">
                  <span className="text-xs px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 tabular-nums">
                    Duplicates: <strong>{health.duplicate_rows}</strong>
                  </span>
                  <span className="text-xs px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 tabular-nums">
                    Label Conflicts: <strong>{health.conflicting_label_rows}</strong>
                  </span>
                  <span className="text-xs px-2.5 py-1 rounded-lg bg-slate-50 border border-slate-200 text-slate-700 tabular-nums">
                    Leakage Risk Rows: <strong>{health.leakage_risk_rows}</strong>
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5 shrink-0">
              {!needsLabeling && (
                <button
                  onClick={() => setShowLabeler((s) => !s)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-slate-100 hover:bg-slate-200/80 text-slate-700 text-xs font-semibold transition"
                >
                  <Tags className="h-3.5 w-3.5" />
                  {showLabeler ? "Hide Labeler" : "Auto-Label Studio"}
                </button>
              )}
              {health.issues.length > 0 && !needsLabeling && (
                <button
                  disabled={busy}
                  onClick={() => void onClean(dataset.id)}
                  className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-amber-50 hover:bg-amber-100 text-amber-900 border border-amber-200 text-sm font-semibold transition disabled:opacity-60"
                >
                  {busy ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Wand2 className="h-4 w-4" />
                  )}
                  Auto-Clean Dataset
                </button>
              )}
              <button
                disabled={needsLabeling}
                onClick={onNext}
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-semibold shadow-xs transition disabled:opacity-40"
              >
                Continue to Train
                <ArrowRight className="h-4 w-4" />
              </button>
            </div>
          </div>

          {/* Issues List */}
          {health.issues.length > 0 ? (
            <div className="p-6 bg-slate-50/50 border-b border-slate-100 grid grid-cols-1 md:grid-cols-2 gap-3">
              {health.issues.map((issue) => {
                const styles =
                  issue.severity === "critical"
                    ? "bg-rose-50/80 border-rose-200 text-rose-900"
                    : issue.severity === "warning"
                      ? "bg-amber-50/80 border-amber-200 text-amber-900"
                      : "bg-sky-50/80 border-sky-200 text-sky-900";
                const Icon =
                  issue.severity === "critical"
                    ? ShieldAlert
                    : issue.severity === "warning"
                      ? AlertTriangle
                      : Info;
                return (
                  <div
                    key={issue.code}
                    className={`rounded-xl border p-4 flex items-start gap-3 ${styles}`}
                  >
                    <Icon className="h-4.5 w-4.5 shrink-0 mt-0.5" />
                    <div className="min-w-0">
                      <div className="text-sm font-semibold">{issue.title}</div>
                      <p className="text-xs opacity-85 mt-0.5">{issue.detail}</p>
                      <p className="text-xs font-medium mt-1.5">
                        Fix: {issue.recommendation}
                      </p>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="px-6 py-4 bg-emerald-50/60 border-b border-emerald-100 flex items-center gap-2.5 text-sm text-emerald-800">
              <CheckCircle2 className="h-4.5 w-4.5 text-emerald-600" />
              Dataset looks spotless — zero duplicates, zero label conflicts, and clean splits ready for training.
            </div>
          )}

          {/* Data Preview Table */}
          <div className="p-6">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-900">
                <FileSpreadsheet className="h-4 w-4 text-slate-400" />
                Data Preview (first {dataset.preview_rows.length} rows)
              </div>
              <div className="flex flex-wrap gap-1.5">
                {health.columns.map((c) => (
                  <span
                    key={c.name}
                    className="text-[11px] px-2 py-0.5 rounded-md bg-slate-100 text-slate-600"
                  >
                    {c.name}: <span className="font-semibold">{c.inferred_type}</span>
                  </span>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto rounded-xl border border-slate-200/80">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200/80">
                  <tr>
                    {dataset.columns.map((col) => (
                      <th
                        key={col}
                        className="px-3.5 py-2.5 font-semibold whitespace-nowrap"
                      >
                        {col}
                        {col === dataset.target_column && (
                          <span className="ml-1.5 text-[10px] px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-700">
                            target
                          </span>
                        )}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {dataset.preview_rows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-slate-50/70">
                      {dataset.columns.map((col) => (
                        <td
                          key={col}
                          className="px-3.5 py-2.5 text-slate-700 max-w-md truncate"
                        >
                          {row[col] === null || row[col] === undefined ? (
                            <span className="text-slate-300 italic">null</span>
                          ) : (
                            String(row[col])
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
