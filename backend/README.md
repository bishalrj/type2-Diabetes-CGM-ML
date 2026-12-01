# T2D CGM Explainable ML Framework — Backend

Backend infrastructure, CGM data pipeline, feature engineering, ML training/evaluation, and prediction API for:
**"Explainable Machine Learning Framework for Early Prediction of Type-2 Diabetes Using Continuous Glucose Monitoring (CGM)."**

## Prerequisites

- Python 3.10
- PostgreSQL (running locally or accessible via `DATABASE_URL`)

## Installation & Local Setup

```powershell
cd C:\Users\vishr\.gemini\antigravity\scratch\t2d-cgm-framework\backend

# 1. Create and activate Python 3.10 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env with your PostgreSQL credentials and optional Nightscout credentials
```

Create the PostgreSQL database (example using `psql`):

```sql
CREATE DATABASE t2d_cgm_db;
```

## Training & Evaluation Pipeline

Train and compare Logistic Regression, Random Forest, and XGBoost with subject-wise splitting, cross-validation, Joblib serialization, and evaluation plot generation:

```powershell
# Train on confirmed clinical cohorts stored in PostgreSQL/SQLAlchemy
python -m app.ml.trainer --source db --version v1.0.0 --seed 42

# Or run the reproducible synthetic cross-sectional benchmark cohort
python -m app.ml.trainer --source demo --version v1.0.0 --seed 42 --demo-subjects 120
```

Generated artifacts:
- Serialized models, background reference & manifest: `artifacts/models/<version>/`
- Evaluation plots (`roc_curves.png`, `pr_curves.png`, `confusion_matrices.png`, `model_comparison.png`, `feature_importance_*.png`): `artifacts/evaluation/<version>/`
- Explainable AI plots (SHAP summary/beeswarm/waterfall/force/bar and LIME charts): `artifacts/xai/<version>/`

## Running the Server

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health Check: `http://127.0.0.1:8000/health`

## Running Tests

```powershell
pytest -v
```
