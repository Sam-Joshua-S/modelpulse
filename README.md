# ModelPulse

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cloudflare%20Workers-F38020?logo=cloudflare&logoColor=white)](https://sam-ai-suite.samjoshua.workers.dev)

> 🚀 **Live Demo:** Try the interactive browser demo (ModelPulse + SkyBot) at **[sam-ai-suite.samjoshua.workers.dev](https://sam-ai-suite.samjoshua.workers.dev)** — no install required.

**Any-File Model Studio with Auto-Labeling, OpenAI Fine-Tune Migration, Structured JSON Extraction & End-to-End Telemetry** — drop labeled or unlabeled business files, inspect data health, train CPU specialist models benchmarked against a baseline, graduate to GPU LLM fine-tuning with zero lock-in, and monitor live accuracy, latency, cost, and drift in one self-hostable studio.

Built for non-technical founders, operations leads, and lean startups who have real business data but no ML engineering team.

## Key Capabilities

1. **Drop any file format (labeled or unlabeled):** Upload `.csv`, `.tsv`, `.xlsx`/`.xls`, `.json`, `.jsonl` (including **OpenAI fine-tuning Chat-JSONL** `{"messages": [...]}` auto-flattened into `prompt` / `system_prompt` / `target`), `.parquet` (optional), `.txt`, `.md`, `.pdf` (with scanned-PDF OCR fallback), `.docx`, images (`.png`, `.jpg`, `.jpeg`, `.webp` via Tesseract OCR with graceful fallback), or a labeled/unlabeled `.zip` folder archive.
2. **Auto-Labeling & Rapid Human Review Studio:** Upload completely unlabeled documents, auto-discover topic clusters via TF-IDF + KMeans or enter candidate labels, bootstrap labels on CPU (zero API keys) or via an OpenAI-compatible/Ollama LLM, and review rapidly with `1`–`9` keyboard shortcuts before saving directly as the target column.
3. **Data Health & Auto-Clean:** Instant 0–100 Data Health Score catching missing targets, exact duplicates, conflicting labels, class imbalance, and train/eval leakage — plus **one-click Auto-Clean**.
4. **Honest Baseline Verdicts, Structured JSON Extraction & Guardrails:** Benchmarks CPU specialist models against a simple baseline on a **frozen stratified evaluation split** across text classification, tabular classification, tabular regression, and **Structured JSON Extraction** (scored by Field-Level F1 & Exact JSON Match). Detects single-class collapse, zero-variance features, NaN metrics, and severe overfitting, and gives a plain-English `Ship` / `Caution` / `Block` verdict.
5. **OpenAI Fine-Tune Migration & 1-Click GPU Fine-Tuning Export:** Includes a built-in **OpenAI 4o-mini Migration (Chat JSONL)** sample, a runnable `OpenAICompatibleAdapter` (Together AI, Fireworks, Ollama, OpenAI-compatible endpoints), and a **1-click Fine-Tuning Bundle ZIP export** (`Chat`, `Alpaca`, or `ShareGPT` JSONL + frozen `eval.jsonl` + ready-to-run `train_unsloth_trl.py` + `eval_harness.py`).
6. **Model Heartbeat (End-to-End Telemetry, Drift & Retrain Loop):** Tracks p50/p95 latency, live vs. eval confidence drop, Total Variation class distribution drift, estimated cost saved vs. a frontier LLM, and inline human feedback (`✓ Correct` / `✎ Fix Label`) feeding **one-click `v(N+1)` retraining** on the exact same frozen eval set.
7. **Enterprise-Readiness Baseline:** Optional `MODELPULSE_API_KEY` authentication on `/api/*`, live **PII redaction** toggle (masks emails, phones, SSNs, credit cards before writing traces), **drift alert webhooks** (`POST` JSON on `retrain_recommended`), and a **Prometheus `/metrics`** exposition endpoint.

## Studio Walkthrough

| 1. Drop & Inspect (Data Health) | 2. Train & Compare (Verdict & Leaderboard) |
| --- | --- |
| ![Drop & Inspect](docs/screenshots/01-drop-and-health.png) | ![Train & Compare](docs/screenshots/02-train-and-verdict.png) |

| 3. Playground & REST API | 4. Model Heartbeat (Telemetry & Drift) |
| --- | --- |
| ![Playground & API](docs/screenshots/03-playground.png) | ![Model Heartbeat](docs/screenshots/04-telemetry-heartbeat.png) |

| 5. Auto-Label & Rapid Review Studio | 6. OpenAI 4o-mini Migration & GPU Export |
| --- | --- |
| ![Auto-Label Studio](docs/screenshots/05-auto-label-studio.png) | ![OpenAI Migration & Export](docs/screenshots/06-openai-migration-and-export.png) |

## Quickstart (Local)

### 1. Backend (FastAPI + SQLite, CPU-only)
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn modelpulse.api:app --reload --port 8000
```

Optional environment variables:
- `MODELPULSE_DATA_DIR` — custom directory for SQLite DB and artifacts
- `MODELPULSE_API_KEY` — enforce `X-API-Key` or `Authorization: Bearer` on `/api/*`
- `MODELPULSE_PII_REDACTION=true` — enable PII redaction on telemetry logging by default
- `MODELPULSE_DRIFT_WEBHOOK_URL` — webhook URL for `retrain_recommended` JSON alerts

### 2. Frontend (Next.js 15 + Tailwind CSS + Recharts)
```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) and pick any of the 5 built-in 10-second sample datasets (**SaaS Support Tickets**, **OpenAI 4o-mini Migration**, **Unlabeled Raw Notes**, **Invoice JSON Extraction**, or **Startup Churn Signals**).

### Docker Compose
```bash
docker compose up --build
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
