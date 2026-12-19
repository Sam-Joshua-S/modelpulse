"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Keyboard,
  Loader2,
  Save,
  Sparkles,
  Tags,
  Wand2,
} from "lucide-react";
import {
  api,
  type AutoLabelSuggestion,
  type DatasetDetail,
} from "@/lib/api";

interface AutoLabelStudioProps {
  dataset: DatasetDetail;
  onLabelsSaved: (updated: DatasetDetail) => void;
}

export function AutoLabelStudio({
  dataset,
  onLabelsSaved,
}: AutoLabelStudioProps) {
  const textCol =
    dataset.columns.find((c) => c.toLowerCase() === "text") ||
    dataset.columns[0];
  const [labelInput, setLabelInput] = useState(
    "billing, bug_report, feature_request, account_access"
  );
  const [targetName, setTargetName] = useState("category");
  const [candidates, setCandidates] = useState<string[]>([]);
  const [suggestions, setSuggestions] = useState<AutoLabelSuggestion[]>([]);
  const [reviewed, setReviewed] = useState<Record<number, string>>({});
  const [activeIdx, setActiveIdx] = useState(0);
  const [busy, setBusy] = useState(false);
  const [saving, setSaving] = useState(false);

  const runBootstrap = async (discover: boolean) => {
    setBusy(true);
    try {
      const parsed = discover
        ? []
        : labelInput
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
      const res = await api.autoLabel(dataset.id, {
        text_column: textCol,
        candidate_labels: parsed,
        mode: "cpu",
        n_clusters: 4,
      });
      setCandidates(res.candidate_labels);
      if (discover) {
        setLabelInput(res.candidate_labels.join(", "));
      }
      setSuggestions(res.suggestions);
      const initial: Record<number, string> = {};
      for (const s of res.suggestions) {
        initial[s.row_index] = s.suggested_label;
      }
      setReviewed(initial);
      setActiveIdx(0);
    } finally {
      setBusy(false);
    }
  };

  const pickLabel = useCallback(
    (label: string) => {
      const item = suggestions[activeIdx];
      if (!item) return;
      setReviewed((prev) => ({ ...prev, [item.row_index]: label }));
      if (activeIdx < suggestions.length - 1) {
        setActiveIdx((i) => i + 1);
      }
    },
    [activeIdx, suggestions]
  );

  // Keyboard shortcuts 1-9 & arrows for rapid human review
  useEffect(() => {
    if (suggestions.length === 0) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key >= "1" && e.key <= "9") {
        const idx = Number(e.key) - 1;
        if (candidates[idx]) {
          e.preventDefault();
          pickLabel(candidates[idx]);
        }
      } else if (e.key === "ArrowRight") {
        setActiveIdx((i) => Math.min(suggestions.length - 1, i + 1));
      } else if (e.key === "ArrowLeft") {
        setActiveIdx((i) => Math.max(0, i - 1));
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [candidates, pickLabel, suggestions.length]);

  const handleSave = async () => {
    setSaving(true);
    try {
      const res = await api.saveLabels(dataset.id, targetName, reviewed);
      onLabelsSaved(res.dataset);
    } finally {
      setSaving(false);
    }
  };

  const current = suggestions[activeIdx];

  return (
    <div className="rounded-2xl bg-gradient-to-br from-indigo-50/80 via-white to-violet-50/60 border border-indigo-200/80 p-6 shadow-2xs space-y-5">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-700">
            <Tags className="h-3.5 w-3.5" />
            Auto-Label &amp; Rapid Human Review Studio
          </div>
          <h3 className="text-base font-bold text-slate-900 mt-0.5">
            Turn unlabeled raw files into a clean labeled training set in seconds
          </h3>
          <p className="text-xs text-slate-600 mt-0.5">
            Zero-cost CPU TF-IDF bootstrapping + KMeans topic discovery (or optional OpenAI/Ollama distillation).
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1 rounded-full bg-white border border-indigo-200 text-indigo-700 shrink-0">
          <Keyboard className="h-3.5 w-3.5" />
          Keys 1–9 to label · ←/→ to step
        </span>
      </div>

      {/* Controls */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
        <div className="md:col-span-6">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
            Candidate Labels (comma-separated)
          </label>
          <input
            type="text"
            value={labelInput}
            onChange={(e) => setLabelInput(e.target.value)}
            className="w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            placeholder="billing, bug_report, feature_request, account_access"
          />
        </div>
        <div className="md:col-span-2">
          <label className="block text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
            Target Column
          </label>
          <input
            type="text"
            value={targetName}
            onChange={(e) => setTargetName(e.target.value)}
            className="w-full rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
          />
        </div>
        <div className="md:col-span-4 flex items-center gap-2">
          <button
            disabled={busy}
            onClick={() => void runBootstrap(false)}
            className="flex-1 inline-flex items-center justify-center gap-1.5 px-3.5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold shadow-xs transition disabled:opacity-60"
          >
            {busy ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Wand2 className="h-3.5 w-3.5" />
            )}
            Auto-Label ({dataset.row_count})
          </button>
          <button
            disabled={busy}
            onClick={() => void runBootstrap(true)}
            className="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl bg-white hover:bg-slate-50 border border-slate-300 text-slate-700 text-xs font-semibold transition disabled:opacity-60"
            title="Auto-discover topic clusters with KMeans"
          >
            <Sparkles className="h-3.5 w-3.5 text-violet-600" />
            Discover
          </button>
        </div>
      </div>

      {/* Rapid Review Card */}
      {current && (
        <div className="rounded-xl bg-white border border-slate-200 p-5 space-y-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs text-slate-500">
            <span className="font-semibold text-slate-700 tabular-nums">
              Item {activeIdx + 1} of {suggestions.length}
            </span>
            <div className="flex items-center gap-3">
              <span className="tabular-nums">
                AI Suggestion:{" "}
                <strong className="text-indigo-700">{current.suggested_label}</strong> (
                {Math.round(current.confidence * 100)}%)
              </span>
              <div className="flex items-center gap-1">
                <button
                  onClick={() => setActiveIdx((i) => Math.max(0, i - 1))}
                  className="p-1 rounded-lg border border-slate-200 hover:bg-slate-50"
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() =>
                    setActiveIdx((i) => Math.min(suggestions.length - 1, i + 1))
                  }
                  className="p-1 rounded-lg border border-slate-200 hover:bg-slate-50"
                >
                  <ChevronRight className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>

          <div className="rounded-xl bg-slate-50 border border-slate-200/80 p-4 text-sm text-slate-800 leading-relaxed">
            &ldquo;{current.text}&rdquo;
          </div>

          <div className="flex flex-wrap gap-2">
            {candidates.map((lbl, idx) => {
              const selected = reviewed[current.row_index] === lbl;
              return (
                <button
                  key={lbl}
                  onClick={() => pickLabel(lbl)}
                  className={`inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold border transition ${
                    selected
                      ? "bg-indigo-600 text-white border-indigo-600 shadow-xs"
                      : "bg-white text-slate-700 border-slate-200 hover:border-indigo-300 hover:bg-indigo-50/40"
                  }`}
                >
                  <span
                    className={`text-[10px] px-1.5 py-0.5 rounded font-mono ${
                      selected
                        ? "bg-indigo-500 text-white"
                        : "bg-slate-100 text-slate-500"
                    }`}
                  >
                    {idx + 1}
                  </span>
                  {lbl}
                </button>
              );
            })}
          </div>

          <div className="pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs text-slate-500 inline-flex items-center gap-1.5">
              <CheckCircle2 className="h-4 w-4 text-emerald-500" />
              All {Object.keys(reviewed).length} rows pre-labeled and ready to save as{" "}
              <code className="bg-slate-100 px-1 py-0.5 rounded text-slate-700">
                {targetName}
              </code>
            </span>
            <button
              disabled={saving}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold shadow-xs transition disabled:opacity-60"
            >
              {saving ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Save className="h-3.5 w-3.5" />
              )}
              Save Labels &amp; Unlock Training
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
