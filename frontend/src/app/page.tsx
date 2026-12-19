"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, CheckCircle2, Sparkles } from "lucide-react";
import {
  api,
  type DatasetDetail,
  type DatasetSummary,
  type ModelDetail,
  type RetrainResponse,
  type TelemetrySummary,
} from "@/lib/api";
import { Sidebar, type StageKey } from "@/components/Sidebar";
import { StageDropInspect } from "@/components/StageDropInspect";
import { StageTrainCompare } from "@/components/StageTrainCompare";
import { StagePlaygroundDeploy } from "@/components/StagePlaygroundDeploy";
import { StageTelemetryHeartbeat } from "@/components/StageTelemetryHeartbeat";
import { StageLineageReport } from "@/components/StageLineageReport";

const STAGE_META: Record<StageKey, { title: string; subtitle: string }> = {
  drop: {
    title: "Drop & Inspect",
    subtitle:
      "Upload labeled or unlabeled files (CSV, XLSX, PDF/OCR, OpenAI Chat-JSONL, ZIP) to run Data Health & Auto-Labeling.",
  },
  train: {
    title: "Train & Compare",
    subtitle:
      "Benchmark CPU specialist models against a baseline on a frozen eval split, or export a GPU fine-tuning bundle.",
  },
  playground: {
    title: "Playground & API",
    subtitle:
      "Test live predictions, score batch files, or drop the REST snippet straight into your app.",
  },
  telemetry: {
    title: "Model Heartbeat",
    subtitle:
      "Monitor live confidence, latency, class drift, cost savings, and retrain from human corrections.",
  },
  lineage: {
    title: "Lineage, Guardrails & Report",
    subtitle:
      "Manage versions, configure PII redaction & drift webhooks, scrape /metrics, or export a shareable brief.",
  },
};

export default function HomePage() {
  const [stage, setStage] = useState<StageKey>("drop");
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [dataset, setDataset] = useState<DatasetDetail | null>(null);
  const [models, setModels] = useState<ModelDetail[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetrySummary | null>(null);
  const [retrainResult, setRetrainResult] = useState<RetrainResponse | null>(
    null
  );
  const [busy, setBusy] = useState(false);
  const [toast, setToast] = useState<{
    kind: "ok" | "err";
    text: string;
  } | null>(null);

  const activeModel = models.find((m) => m.active) ?? models[0] ?? null;

  const notify = (kind: "ok" | "err", text: string) => {
    setToast({ kind, text });
    setTimeout(() => setToast(null), 4500);
  };

  const loadDatasetContext = useCallback(async (datasetId: string) => {
    const [dsDetail, dsModels] = await Promise.all([
      api.getDataset(datasetId),
      api.listModels(datasetId),
    ]);
    setDataset(dsDetail);
    setModels(dsModels);
    const active = dsModels.find((m) => m.active) ?? dsModels[0] ?? null;
    if (active) {
      const tel = await api.getTelemetry(active.id);
      setTelemetry(tel);
    } else {
      setTelemetry(null);
    }
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const list = await api.listDatasets();
      setDatasets(list);
      if (list.length > 0 && !dataset) {
        await loadDatasetContext(list[0].id);
      }
    } catch {
      // Backend might still be starting
    }
  }, [dataset, loadDatasetContext]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const handleSelectDataset = async (id: string) => {
    setRetrainResult(null);
    await loadDatasetContext(id);
  };

  const handleLoadSample = async (sampleId: string) => {
    setBusy(true);
    try {
      const ds = await api.loadSample(sampleId);
      setDatasets(await api.listDatasets());
      setDataset(ds);
      setModels([]);
      setTelemetry(null);
      setRetrainResult(null);
      notify("ok", `Loaded "${ds.name}" (${ds.row_count} rows).`);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Failed to load sample");
    } finally {
      setBusy(false);
    }
  };

  const handleUpload = async (file: File) => {
    setBusy(true);
    try {
      const ds = await api.uploadDataset(file);
      setDatasets(await api.listDatasets());
      setDataset(ds);
      setModels([]);
      setTelemetry(null);
      setRetrainResult(null);
      notify("ok", `Parsed "${file.name}" (${ds.row_count} rows).`);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  };

  const handleClean = async (datasetId: string) => {
    setBusy(true);
    try {
      const res = await api.cleanDataset(datasetId);
      setDataset(res.dataset);
      setDatasets(await api.listDatasets());
      notify(
        "ok",
        `Dataset cleaned — Health score is now ${res.dataset.health.score}/100.`
      );
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Clean failed");
    } finally {
      setBusy(false);
    }
  };

  const handleLabelsSaved = async (updated: DatasetDetail) => {
    setDataset(updated);
    setDatasets(await api.listDatasets());
    notify(
      "ok",
      `Saved labels to "${updated.target_column}" — ready to train!`
    );
  };

  const handleTrain = async (targetColumn: string) => {
    if (!dataset) return;
    setBusy(true);
    try {
      const mdl = await api.trainModel({
        dataset_id: dataset.id,
        target_column: targetColumn,
      });
      const dsModels = await api.listModels(dataset.id);
      setModels(dsModels);
      setTelemetry(await api.getTelemetry(mdl.id));
      notify("ok", `Trained v${mdl.version} (${mdl.best_candidate}).`);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Training failed");
    } finally {
      setBusy(false);
    }
  };

  const handlePredict = async (input: Record<string, unknown> | string) => {
    if (!activeModel) throw new Error("No active model");
    const res = await api.predict(activeModel.id, input);
    setTelemetry(await api.getTelemetry(activeModel.id));
    return res;
  };

  const handlePredictBatch = async (file: File) => {
    if (!activeModel) throw new Error("No active model");
    const res = await api.predictBatch(activeModel.id, file);
    setTelemetry(await api.getTelemetry(activeModel.id));
    notify("ok", `Batch scored ${res.count} items.`);
    return res;
  };

  const handleFeedback = async (
    eventId: string,
    status: "correct" | "corrected",
    correctedLabel?: string
  ) => {
    if (!activeModel) return;
    await api.submitFeedback(eventId, status, correctedLabel);
    setTelemetry(await api.getTelemetry(activeModel.id));
    notify(
      "ok",
      status === "correct"
        ? "Marked prediction as correct."
        : `Logged label correction → "${correctedLabel}".`
    );
  };

  const handleRetrain = async () => {
    if (!activeModel || !dataset) return;
    setBusy(true);
    try {
      const res = await api.retrain(activeModel.id);
      setRetrainResult(res);
      const dsModels = await api.listModels(dataset.id);
      setModels(dsModels);
      setTelemetry(await api.getTelemetry(res.new_model.id));
      notify("ok", `Trained v${res.new_model.version} on the frozen eval set.`);
    } catch (err) {
      notify("err", err instanceof Error ? err.message : "Retrain failed");
    } finally {
      setBusy(false);
    }
  };

  const handleActivate = async (modelId: string) => {
    if (!dataset) return;
    const mdl = await api.activateModel(modelId);
    setModels(await api.listModels(dataset.id));
    setTelemetry(await api.getTelemetry(mdl.id));
    notify("ok", `Switched active model to v${mdl.version}.`);
  };

  return (
    <div className="min-h-screen flex bg-slate-50">
      <Sidebar
        activeStage={stage}
        onSelectStage={setStage}
        datasets={datasets}
        selectedDatasetId={dataset?.id ?? null}
        onSelectDataset={(id) => void handleSelectDataset(id)}
        activeModel={activeModel}
        telemetry={telemetry}
      />

      <main className="flex-1 min-w-0">
        <header className="sticky top-0 z-20 bg-slate-50/90 backdrop-blur-md border-b border-slate-200/70 px-8 py-4 flex items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-bold text-slate-900 tracking-tight">
              {STAGE_META[stage].title}
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">
              {STAGE_META[stage].subtitle}
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            {dataset && (
              <span className="hidden sm:inline-flex items-center gap-1.5 text-xs font-medium px-3 py-1.5 rounded-full bg-white border border-slate-200 text-slate-700 shadow-2xs">
                <Sparkles className="h-3.5 w-3.5 text-indigo-500" />
                {dataset.name}
              </span>
            )}
            {activeModel && (
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-full bg-indigo-50 border border-indigo-200 text-indigo-700">
                v{activeModel.version} · {activeModel.best_candidate}
              </span>
            )}
          </div>
        </header>

        {toast && (
          <div className="fixed bottom-6 right-6 z-50">
            <div
              className={`rounded-xl px-4 py-3 shadow-lg border text-sm font-medium flex items-center gap-2.5 ${
                toast.kind === "ok"
                  ? "bg-slate-900 text-white border-slate-800"
                  : "bg-rose-600 text-white border-rose-700"
              }`}
            >
              {toast.kind === "ok" ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-400" />
              ) : (
                <AlertCircle className="h-4 w-4 text-rose-200" />
              )}
              {toast.text}
            </div>
          </div>
        )}

        <div className="max-w-6xl mx-auto px-8 py-7">
          {stage === "drop" && (
            <StageDropInspect
              dataset={dataset}
              busy={busy}
              onUpload={handleUpload}
              onLoadSample={handleLoadSample}
              onClean={handleClean}
              onLabelsSaved={(updated) => void handleLabelsSaved(updated)}
              onNext={() => setStage("train")}
            />
          )}
          {stage === "train" && (
            <StageTrainCompare
              dataset={dataset}
              model={activeModel}
              busy={busy}
              onTrain={handleTrain}
              onNext={() => setStage("playground")}
            />
          )}
          {stage === "playground" && (
            <StagePlaygroundDeploy
              dataset={dataset}
              model={activeModel}
              onPredict={handlePredict}
              onPredictBatch={handlePredictBatch}
              onNext={() => setStage("telemetry")}
            />
          )}
          {stage === "telemetry" && (
            <StageTelemetryHeartbeat
              model={activeModel}
              telemetry={telemetry}
              retrainResult={retrainResult}
              busy={busy}
              onRefresh={async () => {
                if (activeModel) {
                  setTelemetry(await api.getTelemetry(activeModel.id));
                }
              }}
              onFeedback={handleFeedback}
              onRetrain={handleRetrain}
              onActivate={handleActivate}
            />
          )}
          {stage === "lineage" && (
            <StageLineageReport
              models={models}
              activeModel={activeModel}
              onActivate={handleActivate}
            />
          )}
        </div>
      </main>
    </div>
  );
}
