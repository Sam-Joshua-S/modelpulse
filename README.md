# ModelPulse

**Any-File Model Studio with End-to-End Telemetry** — drop any business file, inspect data health, train CPU specialist models benchmarked against a baseline, and monitor live accuracy, latency, cost, and drift in one self-hostable studio.

Built for non-technical founders, operations leads, and lean startups who have real business data but no ML engineering team.

## Why ModelPulse?

1. **Drop any file format:** Upload `.csv`, `.tsv`, `.xlsx`/`.xls`, `.json`, `.jsonl`, `.parquet` (optional), `.txt`, `.md`, `.pdf`, `.docx`, or a **labeled `.zip` folder archive** (e.g. `refunds/*.pdf`, `bugs/*.txt`).
2. **Data Health before training:** Instant 0–100 Data Health Score catching missing targets, exact duplicates, conflicting labels, class imbalance, and train/eval leakage — plus **one-click Auto-Clean**.
3. **Honest baseline verdicts & silent-failure guardrails:** Every run benchmarks 4 CPU candidates against a simple baseline on a **frozen stratified evaluation split** and gives a plain-English verdict (`Ship`, `Caution` — explicitly recommending prompting a frontier LLM when training isn't worth it — or `Block` on single-class collapse / overfitting).
4. **Live Playground, Batch Scoring & API:** Test inputs interactively, score uploaded files in batch, or copy ready-to-run `cURL`, Python, and JavaScript snippets.
5. **Model Heartbeat (End-to-End Telemetry & Retrain Loop):** Tracks p50/p95 latency, live vs. eval confidence drop, Total Variation class distribution drift, estimated cost saved vs. a frontier LLM, and inline human feedback (`✓ Correct` / `✎ Fix Label`) that feeds directly into **one-click `v(N+1)` retraining** on the exact same frozen eval set.
6. **Extensible `TrainerAdapter`:** Subclass `modelpulse.trainer.TrainerAdapter` to plug in external LLM fine-tuning providers (Unsloth, Together, OpenAI-compatible) while keeping the same dataset health, frozen eval, and live telemetry loop.

## Studio Walkthrough

| 1. Drop & Inspect (Data Health) | 2. Train & Compare (Verdict & Leaderboard) |
| --- | --- |
| ![Drop & Inspect](docs/screenshots/01-drop-and-health.png) | ![Train & Compare](docs/screenshots/02-train-and-verdict.png) |

| 3. Playground & REST API | 4. Model Heartbeat (Telemetry & Drift) |
| --- | --- |
| ![Playground & API](docs/screenshots/03-playground.png) | ![Model Heartbeat](docs/screenshots/04-telemetry-heartbeat.png) |

## Quickstart (Local)

### 1. Backend (FastAPI + SQLite, CPU-only)
```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn modelpulse.api:app --reload --port 8000
```

### 2. Frontend (Next.js 15 + Tailwind CSS + Recharts)
```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) and click **SaaS Support Tickets** or **Startup Churn Signals** to experience the full 5-stage loop in 10 seconds.

### Docker Compose
```bash
docker compose up --build
```

## Architecture

- `backend/modelpulse/ingestion.py` — Modular `ParserRegistry` for 12+ file formats + labeled ZIP folders
- `backend/modelpulse/health.py` — 0–100 Data Health diagnostics + one-click `clean_dataframe`
- `backend/modelpulse/trainer.py` — Frozen eval splits, text/tabular/regression candidates, silent-failure checks, verdicts, error gallery, and `TrainerAdapter` ABC
- `backend/modelpulse/telemetry.py` — Prediction tracing, latency percentiles, confidence & class-shift drift detection, human-in-the-loop `v(N+1)` retrain, and standalone HTML report generator
- `frontend/src/components/` — 5-stage visual studio (`Drop & Inspect`, `Train & Compare`, `Playground & API`, `Model Heartbeat`, `Lineage & Report`)

## License

Apache-2.0 — see [LICENSE](LICENSE).
