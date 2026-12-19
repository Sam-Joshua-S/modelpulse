export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface HealthIssue {
  code: string;
  severity: "info" | "warning" | "critical";
  title: string;
  detail: string;
  recommendation: string;
  affected_rows: number;
}

export interface ColumnProfile {
  name: string;
  inferred_type: "text" | "numeric" | "categorical" | "boolean";
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  sample_values: string[];
}

export interface DataHealthReport {
  score: number;
  grade: "ready" | "needs_attention" | "at_risk";
  row_count: number;
  column_count: number;
  duplicate_rows: number;
  conflicting_label_rows: number;
  leakage_risk_rows: number;
  class_imbalance_ratio: number | null;
  underrepresented_classes: string[];
  suggested_target: string | null;
  suggested_task:
    | "text_classification"
    | "tabular_classification"
    | "tabular_regression"
    | "json_extraction"
    | null;
  needs_labeling?: boolean;
  columns: ColumnProfile[];
  issues: HealthIssue[];
}

export interface DatasetSummary {
  id: string;
  name: string;
  filename: string;
  file_format: string;
  row_count: number;
  columns: string[];
  target_column: string | null;
  task_type: string | null;
  health_score: number;
  is_cleaned: boolean;
  created_at: string;
}

export interface DatasetDetail extends DatasetSummary {
  health: DataHealthReport;
  preview_rows: Record<string, unknown>[];
}

export interface AutoLabelSuggestion {
  row_index: number;
  text: string;
  suggested_label: string;
  confidence: number;
}

export interface AutoLabelResponse {
  dataset_id: string;
  text_column: string;
  mode: string;
  candidate_labels: string[];
  total_rows: number;
  suggestions: AutoLabelSuggestion[];
}

export interface EnterpriseSettings {
  pii_redaction_enabled: boolean;
  drift_webhook_url: string | null;
}

export interface CandidateResult {
  name: string;
  family: string;
  is_baseline: boolean;
  primary_metric_name: string;
  primary_metric: number;
  secondary_metric_name: string;
  secondary_metric: number;
  train_metric: number;
  overfit_gap: number;
  avg_latency_ms: number;
  selected: boolean;
}

export interface ErrorExample {
  row_index: number;
  input_preview: string;
  true_label: string;
  predicted_label: string;
  confidence: number;
}

export interface ModelDetail {
  id: string;
  dataset_id: string;
  name: string;
  version: number;
  task_type: string;
  target_column: string;
  feature_columns: string[];
  active: boolean;
  best_candidate: string;
  baseline_metrics: Record<string, number>;
  best_metrics: Record<string, number>;
  candidates: CandidateResult[];
  verdict_level: "ship" | "caution" | "block";
  verdict_title: string;
  verdict_summary: string;
  warnings: string[];
  error_gallery: ErrorExample[];
  eval_class_dist: Record<string, number>;
  eval_avg_confidence: number;
  train_rows: number;
  eval_rows: number;
  corrections_used: number;
  parent_model_id: string | null;
  created_at: string;
}

export interface PredictResponse {
  event_id: string;
  model_id: string;
  model_version: number;
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  latency_ms: number;
  estimated_cost_usd: number;
  frontier_baseline_cost_usd: number;
  created_at: string;
}

export interface TelemetryEventItem {
  id: string;
  model_id: string;
  model_version: number;
  input_preview: string;
  input_data: Record<string, unknown>;
  prediction: string;
  confidence: number;
  probabilities: Record<string, number>;
  latency_ms: number;
  estimated_cost_usd: number;
  frontier_baseline_cost_usd: number;
  feedback_status: "none" | "correct" | "corrected";
  corrected_label: string | null;
  created_at: string;
}

export interface TelemetryBucket {
  bucket: string;
  count: number;
  avg_confidence: number;
  avg_latency_ms: number;
}

export interface TelemetrySummary {
  model_id: string;
  model_version: number;
  total_requests: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  avg_live_confidence: number;
  eval_avg_confidence: number;
  confidence_delta: number;
  distribution_shift: number;
  eval_distribution: Record<string, number>;
  live_distribution: Record<string, number>;
  verified_count: number;
  corrected_count: number;
  human_verified_accuracy: number | null;
  total_cost_usd: number;
  frontier_cost_usd: number;
  estimated_cost_saved_usd: number;
  drift_status: "healthy" | "watch" | "retrain_recommended";
  drift_reason: string;
  pending_corrections: number;
  timeseries: TelemetryBucket[];
  recent_events: TelemetryEventItem[];
}

export interface RetrainResponse {
  new_model: ModelDetail;
  previous_model: ModelDetail;
  metric_delta: number;
  metric_name: string;
  improved: boolean;
  summary: string;
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.detail) msg = String(body.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listDatasets: () => req<DatasetSummary[]>("/api/datasets"),
  getDataset: (id: string) => req<DatasetDetail>(`/api/datasets/${id}`),
  loadSample: (sampleId: string) =>
    req<DatasetDetail>(`/api/datasets/sample/${sampleId}`, { method: "POST" }),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<DatasetDetail>("/api/datasets/upload", {
      method: "POST",
      body: fd,
    });
  },
  cleanDataset: (id: string) =>
    req<{ dataset: DatasetDetail; stats: Record<string, number> }>(
      `/api/datasets/${id}/clean`,
      { method: "POST" }
    ),
  autoLabel: (
    datasetId: string,
    payload: {
      text_column: string;
      candidate_labels: string[];
      mode?: "cpu" | "llm";
      n_clusters?: number;
      llm_base_url?: string;
      llm_api_key?: string;
      llm_model?: string;
    }
  ) =>
    req<AutoLabelResponse>(`/api/datasets/${datasetId}/auto-label`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  saveLabels: (
    datasetId: string,
    targetColumn: string,
    labels: Record<number, string>
  ) =>
    req<{ summary: Record<string, unknown>; dataset: DatasetDetail }>(
      `/api/datasets/${datasetId}/labels`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target_column: targetColumn, labels }),
      }
    ),
  exportBundleUrl: (
    datasetId: string,
    format: "chat" | "alpaca" | "sharegpt" = "chat"
  ) => `${API_BASE}/api/datasets/${datasetId}/export-bundle?format=${format}`,
  getEnterpriseSettings: () => req<EnterpriseSettings>("/api/settings/enterprise"),
  updateEnterpriseSettings: (payload: Partial<EnterpriseSettings>) =>
    req<EnterpriseSettings>("/api/settings/enterprise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listModels: (datasetId?: string) =>
    req<ModelDetail[]>(
      datasetId ? `/api/models?dataset_id=${datasetId}` : "/api/models"
    ),
  trainModel: (payload: {
    dataset_id: string;
    target_column: string;
    model_name?: string;
    task_type?: string;
  }) =>
    req<ModelDetail>("/api/models/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  activateModel: (modelId: string) =>
    req<ModelDetail>(`/api/models/${modelId}/activate`, { method: "POST" }),
  predict: (modelId: string, input: Record<string, unknown> | string) =>
    req<PredictResponse>(`/api/models/${modelId}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ input }),
    }),
  predictBatch: (modelId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<{ count: number; results: PredictResponse[] }>(
      `/api/models/${modelId}/predict/batch`,
      { method: "POST", body: fd }
    );
  },
  getTelemetry: (modelId: string) =>
    req<TelemetrySummary>(`/api/models/${modelId}/telemetry`),
  submitFeedback: (
    eventId: string,
    status: "correct" | "corrected",
    correctedLabel?: string
  ) =>
    req<TelemetryEventItem>(`/api/telemetry/events/${eventId}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        status,
        corrected_label: correctedLabel ?? null,
      }),
    }),
  retrain: (modelId: string) =>
    req<RetrainResponse>(`/api/models/${modelId}/retrain`, { method: "POST" }),
  reportUrl: (modelId: string) => `${API_BASE}/api/models/${modelId}/report`,
  metricsUrl: () => `${API_BASE}/metrics`,
};
