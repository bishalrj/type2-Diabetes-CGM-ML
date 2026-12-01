# Explainable Machine Learning Framework for Early Prediction of Type-2 Diabetes Using Continuous Glucose Monitoring (CGM)

Full-stack research platform combining a FastAPI + PostgreSQL/SQLAlchemy CGM data pipeline, feature engineering, Scikit-learn/XGBoost model training, SHAP/LIME explainability, and an interactive Next.js healthcare analytics dashboard.

## Architecture

- `backend/` — FastAPI REST API, SQLAlchemy models, CGM preprocessing pipeline, Nightscout & CSV/clinical dataset loaders, 24h/7d feature engineering, ML training/evaluation (`LogisticRegression`, `RandomForest`, `XGBoost`), and SHAP/LIME explainability.
- `frontend/` — Next.js (App Router), React, TypeScript, Tailwind CSS, Recharts, Lucide React, Axios, and jsPDF report export.

## Prerequisites

- Python 3.10
- Node.js 18+ (verified with Node v24.14.0)
- PostgreSQL (or SQLite URL for quick local demo)

## 1. Backend Setup & Startup

```powershell
cd C:\Users\vishr\.gemini\antigravity\scratch\t2d-cgm-framework\backend

# Activate the Python 3.10 virtual environment (or create with: python -m venv .venv && pip install -r requirements.txt)
.\.venv\Scripts\Activate.ps1

# Configure environment variables
Copy-Item .env.example .env
# Edit .env with your PostgreSQL DATABASE_URL (and optional Nightscout credentials)

# Train / verify models & background artifacts (if not already present)
python -m app.ml.trainer --source demo --version v1.0.0 --seed 42

# Start FastAPI backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- Backend Tests: `pytest -v`

## 2. Frontend Setup & Startup

```powershell
cd C:\Users\vishr\.gemini\antigravity\scratch\t2d-cgm-framework\frontend

# Install dependencies (already installed if cloned/run locally)
npm install

# Configure API URL
Copy-Item .env.example .env.local

# Development mode
npm run dev

# Or production build & start
npm run build
npm run start
```

Open `http://localhost:3000` in your browser.

## Dashboard Pages

1. **Overview (`/`)** — Cohort KPIs, glucose trend chart, data quality status, and recent prediction history.
2. **Live CGM Monitoring (`/monitoring`)** — Periodic auto-refresh, Nightscout sync, simulated CGM demo mode, CSV/XLSX upload, TIR/TAR/TBR breakdown, historical graph, and hourly daily patterns.
3. **Diabetes Risk Prediction (`/prediction`)** — Auto-fetched CGM telemetry + optional clinical inputs (`Age`, `BMI`, `HbA1c`, `BP`, `Family History`, etc.) with model score, tier, and data quality reporting.
4. **Explainable AI (`/xai`)** — Global SHAP importance & beeswarm plots, local SHAP waterfall & contribution bars, LIME local rule weights & fidelity $R^2$, and SHAP vs. LIME consistency comparison.
5. **Prediction History (`/history`)** — Filterable and sortable audit log of predictions, model versions, and cached explanation states.
6. **Reports (`/reports`)** — Printable preview and downloadable PDF reports containing patient ID, CGM stats, clinical inputs, prediction, SHAP, and LIME explanations.

## Multi-Source Acquisition & Simulation Endpoints

- **Unified Schema (`GET /api/cgm/unified`):** Normalizes Public Datasets (`public_dataset`), Nightscout (`nightscout`), and Synthetic Simulation (`synthetic_simulation`) into `UnifiedCGMRecord` (`patient_id`, `timestamp`, `glucose_value`, `glucose_unit`, `source_type`, `dataset_id`, `is_synthetic`).
- **Continuous Simulation API:**
  - `POST /api/simulation/start`
  - `POST /api/simulation/stop`
  - `GET /api/simulation/status`
  - `GET /api/simulation/readings`
  - `POST /api/simulation/configure`

## Research & Privacy Notice

- Nightscout credentials are stored only on the backend via environment variables and never exposed to the frontend.
- Simulated CGM data is strictly tagged `is_simulated=true` and never treated as confirmed clinical diagnoses.
- This prototype is for research screening and explainability demonstration only—not for medical diagnosis or treatment.
