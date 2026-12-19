"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  ArrowRight,
  Check,
  Code2,
  Copy,
  FileUp,
  Loader2,
  Play,
  Sparkles,
  Zap,
} from "lucide-react";
import {
  API_BASE,
  type DatasetDetail,
  type ModelDetail,
  type PredictResponse,
} from "@/lib/api";

interface StagePlaygroundDeployProps {
  dataset: DatasetDetail | null;
  model: ModelDetail | null;
  onPredict: (input: Record<string, unknown> | string) => Promise<PredictResponse>;
  onPredictBatch: (file: File) => Promise<{ count: number; results: PredictResponse[] }>;
  onNext: () => void;
}

export function StagePlaygroundDeploy({
  dataset,
  model,
  onPredict,
  onPredictBatch,
  onNext,
}: StagePlaygroundDeployProps) {
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [batchResult, setBatchResult] = useState<{
    count: number;
    results: PredictResponse[];
  } | null>(null);
  const [busy, setBusy] = useState(false);
  const [batchBusy, setBatchBusy] = useState(false);
  const [codeTab, setCodeTab] = useState<"curl" | "python" | "js">("curl");
  const [copied, setCopied] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!model) return;
    const initial: Record<string, string> = {};
    const sampleRow = dataset?.preview_rows?.[0];
    for (const col of model.feature_columns) {
      if (model.task_type === "text_classification" && model.feature_columns.length === 1) {
        initial[col] =
          "We were double-charged on our monthly Visa invoice and need a refund plus updated VAT receipt.";
      } else if (sampleRow && sampleRow[col] !== undefined && sampleRow[col] !== null) {
        initial[col] = String(sampleRow[col]);
      } else {
        initial[col] = "";
      }
    }
    setFormValues(initial);
    setResult(null);
  }, [model, dataset]);

  if (!model) {
    return (
      <div className="rounded-2xl bg-white border border-slate-200 p-10 text-center text-slate-500">
        Train a model in Stage 2 first to test live predictions and get API snippets.
      </div>
    );
  }

  const buildPayload = (): Record<string, unknown> => {
    const payload: Record<string, unknown> = {};
    for (const col of model.feature_columns) {
      const raw = formValues[col] ?? "";
      const num = Number(raw);
      payload[col] =
        model.task_type !== "text_classification" && raw.trim() !== "" && !Number.isNaN(num)
          ? num
          : raw;
    }
    return payload;
  };

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const res = await onPredict(buildPayload());
      setResult(res);
    } finally {
      setBusy(false);
    }
  };

  const handleBatch = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBatchBusy(true);
    try {
      const res = await onPredictBatch(files[0]);
      setBatchResult(res);
    } finally {
      setBatchBusy(false);
    }
  };

  const sampleJson = JSON.stringify({ input: buildPayload() }, null, 2);
  const snippets = {
    curl: `curl -X POST ${API_BASE}/api/models/${model.id}/predict \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify({ input: buildPayload() })}'`,
    python: `import requests

resp = requests.post(
    "${API_BASE}/api/models/${model.id}/predict",
    json=${sampleJson},
)
print(resp.json())`,
    js: `const res = await fetch("${API_BASE}/api/models/${model.id}/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(${sampleJson}),
});
const data = await res.json();
console.log(data);`,
  };

  const handleCopy = () => {
    void navigator.clipboard.writeText(snippets[codeTab]);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const isSingleText =
    model.task_type === "text_classification" && model.feature_columns.length === 1;

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Live Try-It Form */}
        <div className="lg:col-span-7 rounded-2xl bg-white border border-slate-200/80 p-6 shadow-2xs space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-slate-900 flex items-center gap-2">
                <Sparkles className="h-4.5 w-4.5 text-indigo-600" />
                Try it Live — {model.name} (v{model.version})
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Every call here is automatically logged to Model Heartbeat telemetry.
              </p>
            </div>
            <button
              onClick={onNext}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-indigo-600 hover:text-indigo-800"
            >
              View Heartbeat
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <form onSubmit={(e) => void handleRun(e)} className="space-y-4">
            {isSingleText ? (
              <div>
                <label className="block text-xs font-semibold text-slate-600 mb-1.5">
                  {model.feature_columns[0]}
                </label>
                <textarea
                  rows={4}
                  value={formValues[model.feature_columns[0]] ?? ""}
                  onChange={(e) =>
                    setFormValues({
                      ...formValues,
                      [model.feature_columns[0]]: e.target.value,
                    })
                  }
                  className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                  placeholder="Paste any customer message, document snippet, or support ticket..."
                />
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {model.feature_columns.map((col) => (
                  <div key={col}>
                    <label className="block text-xs font-semibold text-slate-600 mb-1">
                      {col}
                    </label>
                    <input
                      type="text"
                      value={formValues[col] ?? ""}
                      onChange={(e) =>
                        setFormValues({ ...formValues, [col]: e.target.value })
                      }
                      className="w-full rounded-xl border border-slate-300 px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-indigo-500"
                    />
                  </div>
                ))}
              </div>
            )}

            <button
              type="submit"
              disabled={busy}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-sm font-semibold shadow-xs transition disabled:opacity-60"
            >
              {busy ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Play className="h-4 w-4" />
              )}
              Run Prediction
            </button>
          </form>

          {/* Prediction Result Card */}
          {result && (
            <div className="rounded-xl bg-slate-50 border border-slate-200/90 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Predicted {model.target_column}
                  </div>
                  <div className="text-2xl font-bold text-slate-900 mt-0.5">
                    {result.prediction}
                  </div>
                </div>
                <div className="flex items-center gap-2.5 tabular-nums">
                  <div className="px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-center">
                    <div className="text-[10px] uppercase text-slate-400">Confidence</div>
                    <div className="text-sm font-bold text-indigo-600">
                      {(result.confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="px-3 py-1.5 rounded-xl bg-white border border-slate-200 text-center">
                    <div className="text-[10px] uppercase text-slate-400">Latency</div>
                    <div className="text-sm font-bold text-emerald-600 flex items-center gap-0.5">
                      <Zap className="h-3.5 w-3.5" />
                      {result.latency_ms.toFixed(2)} ms
                    </div>
                  </div>
                </div>
              </div>

              {/* Class Probability Bars */}
              {Object.keys(result.probabilities).length > 0 && (
                <div className="space-y-2 pt-2 border-t border-slate-200/70">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Class Probabilities
                  </div>
                  {Object.entries(result.probabilities)
                    .slice(0, 5)
                    .map(([cls, prob]) => (
                      <div key={cls} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="font-medium text-slate-700">{cls}</span>
                          <span className="tabular-nums text-slate-500">
                            {(prob * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 rounded-full bg-slate-200/80 overflow-hidden">
                          <div
                            className="h-full rounded-full bg-indigo-600 transition-all"
                            style={{ width: `${Math.max(2, prob * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right: Batch File Tester + API Integration */}
        <div className="lg:col-span-5 space-y-5">
          {/* Batch File Tester */}
          <div className="rounded-2xl bg-white border border-slate-200/80 p-5 shadow-2xs space-y-3">
            <h4 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <FileUp className="h-4 w-4 text-indigo-600" />
              Batch File Tester
            </h4>
            <p className="text-xs text-slate-500">
              Drop a CSV, JSONL, TXT, PDF, or DOCX file to score up to 100 rows at once.
            </p>
            <input
              ref={fileRef}
              type="file"
              className="hidden"
              accept=".csv,.tsv,.xlsx,.json,.jsonl,.txt,.md,.pdf,.docx"
              onChange={(e) => void handleBatch(e.target.files)}
            />
            <button
              disabled={batchBusy}
              onClick={() => fileRef.current?.click()}
              className="w-full py-3 px-4 rounded-xl border border-dashed border-slate-300 hover:border-indigo-400 hover:bg-indigo-50/30 text-xs font-semibold text-slate-700 transition flex items-center justify-center gap-2"
            >
              {batchBusy ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <FileUp className="h-4 w-4 text-indigo-600" />
              )}
              Choose File for Batch Scoring
            </button>
            {batchResult && (
              <div className="rounded-xl bg-emerald-50 border border-emerald-200 p-3 text-xs text-emerald-900">
                Scored <strong>{batchResult.count}</strong> items and logged all traces to Model Heartbeat.
              </div>
            )}
          </div>

          {/* API Integration Drawer */}
          <div className="rounded-2xl bg-slate-900 text-slate-100 p-5 shadow-sm space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-semibold flex items-center gap-2">
                <Code2 className="h-4 w-4 text-indigo-400" />
                Live REST Endpoint
              </h4>
              <div className="flex items-center gap-1 bg-slate-800 p-0.5 rounded-lg text-[11px]">
                {(["curl", "python", "js"] as const).map((tab) => (
                  <button
                    key={tab}
                    onClick={() => setCodeTab(tab)}
                    className={`px-2.5 py-1 rounded-md font-medium transition ${
                      codeTab === tab
                        ? "bg-indigo-600 text-white"
                        : "text-slate-400 hover:text-white"
                    }`}
                  >
                    {tab === "curl" ? "cURL" : tab === "python" ? "Python" : "JS"}
                  </button>
                ))}
              </div>
            </div>

            <pre className="text-[11px] leading-relaxed bg-slate-950/80 border border-slate-800 rounded-xl p-3.5 overflow-x-auto text-indigo-200">
              <code>{snippets[codeTab]}</code>
            </pre>

            <button
              onClick={handleCopy}
              className="w-full py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-semibold text-white transition flex items-center justify-center gap-1.5"
            >
              {copied ? (
                <>
                  <Check className="h-3.5 w-3.5 text-emerald-400" />
                  Copied to clipboard
                </>
              ) : (
                <>
                  <Copy className="h-3.5 w-3.5" />
                  Copy {codeTab.toUpperCase()} Snippet
                </>
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
