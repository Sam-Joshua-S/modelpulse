"use client";

import React from "react";
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  FileText,
  GitBranch,
  Play,
  Sparkles,
  UploadCloud,
} from "lucide-react";
import type {
  DatasetSummary,
  ModelDetail,
  TelemetrySummary,
} from "@/lib/api";

export type StageKey =
  | "drop"
  | "train"
  | "playground"
  | "telemetry"
  | "lineage";

interface SidebarProps {
  activeStage: StageKey;
  onSelectStage: (stage: StageKey) => void;
  datasets: DatasetSummary[];
  selectedDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  activeModel: ModelDetail | null;
  telemetry: TelemetrySummary | null;
}

const STAGES: {
  key: StageKey;
  step: string;
  label: string;
  sub: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  {
    key: "drop",
    step: "01",
    label: "Drop & Inspect",
    sub: "Any file + Data Health",
    icon: UploadCloud,
  },
  {
    key: "train",
    step: "02",
    label: "Train & Compare",
    sub: "Baseline verdict & errors",
    icon: Cpu,
  },
  {
    key: "playground",
    step: "03",
    label: "Playground & API",
    sub: "Try live, batch & code",
    icon: Play,
  },
  {
    key: "telemetry",
    step: "04",
    label: "Model Heartbeat",
    sub: "Live drift & retrain loop",
    icon: Activity,
  },
  {
    key: "lineage",
    step: "05",
    label: "Lineage & Report",
    sub: "Versions & HTML export",
    icon: GitBranch,
  },
];

export function Sidebar({
  activeStage,
  onSelectStage,
  datasets,
  selectedDatasetId,
  onSelectDataset,
  activeModel,
  telemetry,
}: SidebarProps) {
  const driftBadge =
    telemetry?.drift_status === "retrain_recommended"
      ? { text: "Retrain", cls: "bg-rose-100 text-rose-700 border-rose-200" }
      : telemetry?.drift_status === "watch"
        ? { text: "Watch", cls: "bg-amber-100 text-amber-700 border-amber-200" }
        : telemetry && telemetry.total_requests > 0
          ? {
              text: "Healthy",
              cls: "bg-emerald-100 text-emerald-700 border-emerald-200",
            }
          : null;

  return (
    <aside className="w-72 shrink-0 border-r border-slate-200/80 bg-white flex flex-col h-screen sticky top-0">
      {/* Brand */}
      <div className="px-5 py-5 border-b border-slate-100 flex items-center gap-3">
        <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-indigo-600 to-violet-600 text-white flex items-center justify-center shadow-sm shadow-indigo-500/20">
          <Sparkles className="h-4.5 w-4.5" />
        </div>
        <div>
          <div className="font-semibold text-slate-900 tracking-tight leading-tight flex items-center gap-1.5">
            ModelPulse
            <span className="text-[10px] font-medium px-1.5 py-0.5 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-100">
              Studio
            </span>
          </div>
          <p className="text-xs text-slate-500">Any-File ML + Telemetry</p>
        </div>
      </div>

      {/* 5-Stage Workflow */}
      <div className="px-3 py-4 flex-1 overflow-y-auto space-y-6">
        <div>
          <div className="px-2.5 mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Studio Workflow
          </div>
          <nav className="space-y-1">
            {STAGES.map((stage) => {
              const Icon = stage.icon;
              const isActive = activeStage === stage.key;
              const isDone =
                (stage.key === "drop" && Boolean(selectedDatasetId)) ||
                (stage.key === "train" && Boolean(activeModel)) ||
                (stage.key === "playground" &&
                  Boolean(telemetry && telemetry.total_requests > 0)) ||
                (stage.key === "telemetry" &&
                  Boolean(telemetry && telemetry.verified_count > 0));

              return (
                <button
                  key={stage.key}
                  onClick={() => onSelectStage(stage.key)}
                  className={`w-full text-left px-3 py-2.5 rounded-xl transition-all flex items-center gap-3 group ${
                    isActive
                      ? "bg-indigo-50/90 text-indigo-950 ring-1 ring-indigo-200/80 shadow-xs"
                      : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                  }`}
                >
                  <div
                    className={`h-8 w-8 rounded-lg flex items-center justify-center shrink-0 transition-colors ${
                      isActive
                        ? "bg-indigo-600 text-white shadow-xs"
                        : "bg-slate-100 text-slate-500 group-hover:bg-slate-200/70"
                    }`}
                  >
                    <Icon className="h-4 w-4" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1">
                      <span className="text-sm font-medium truncate">
                        {stage.label}
                      </span>
                      {stage.key === "telemetry" && driftBadge ? (
                        <span
                          className={`text-[10px] font-semibold px-1.5 py-0.5 rounded-full border ${driftBadge.cls}`}
                        >
                          {driftBadge.text}
                        </span>
                      ) : isDone ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 shrink-0" />
                      ) : (
                        <span className="text-[10px] text-slate-400 tabular-nums">
                          {stage.step}
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-500 truncate">
                      {stage.sub}
                    </p>
                  </div>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Datasets Switcher */}
        <div>
          <div className="px-2.5 mb-2 flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Datasets ({datasets.length})
            </span>
          </div>
          {datasets.length === 0 ? (
            <div className="mx-2 px-3 py-3 rounded-xl border border-dashed border-slate-200 text-xs text-slate-400">
              Drop a file or load a sample to begin.
            </div>
          ) : (
            <div className="space-y-1">
              {datasets.map((ds) => {
                const selected = ds.id === selectedDatasetId;
                return (
                  <button
                    key={ds.id}
                    onClick={() => onSelectDataset(ds.id)}
                    className={`w-full text-left px-3 py-2 rounded-xl transition flex items-center gap-2.5 ${
                      selected
                        ? "bg-slate-900 text-white shadow-xs"
                        : "text-slate-600 hover:bg-slate-100"
                    }`}
                  >
                    <Database
                      className={`h-3.5 w-3.5 shrink-0 ${
                        selected ? "text-indigo-300" : "text-slate-400"
                      }`}
                    />
                    <div className="min-w-0 flex-1">
                      <div className="text-xs font-medium truncate">
                        {ds.name}
                      </div>
                      <div
                        className={`text-[10px] tabular-nums ${
                          selected ? "text-slate-300" : "text-slate-400"
                        }`}
                      >
                        {ds.row_count} rows · {ds.file_format.toUpperCase()} ·{" "}
                        {ds.health_score}/100
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Active Model Footer */}
      <div className="p-3.5 border-t border-slate-100 bg-slate-50/70">
        {activeModel ? (
          <div className="rounded-xl bg-white border border-slate-200/80 p-3 shadow-2xs">
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-emerald-700">
                <span className="h-2 w-2 rounded-full bg-emerald-500 animate-pulse" />
                Active Model v{activeModel.version}
              </span>
              <span className="text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">
                CPU
              </span>
            </div>
            <div className="text-xs font-medium text-slate-900 truncate">
              {activeModel.best_candidate}
            </div>
            <div className="text-[11px] text-slate-500 mt-0.5 flex items-center gap-1">
              <FileText className="h-3 w-3" />
              Target: <span className="font-medium">{activeModel.target_column}</span>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-400 px-1">
            No active model trained yet
          </div>
        )}
      </div>
    </aside>
  );
}
