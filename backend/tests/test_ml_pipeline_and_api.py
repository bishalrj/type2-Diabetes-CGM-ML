"""Tests for ML training, evaluation, plot generation, and prediction/model API endpoints."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import get_settings
from app.ml.dataset_builder import generate_synthetic_benchmark_dataset
from app.ml.trainer import train_and_evaluate_models
from app.models import ModelMetadata


def test_training_pipeline_and_prediction_endpoints(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Train all 3 models, verify artifacts/plots/DB metadata, and test all 5 new API routes."""
    model_root = tmp_path / "models"
    eval_root = tmp_path / "evaluation"

    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(model_root))
    monkeypatch.setenv("EVALUATION_ARTIFACTS_DIR", str(eval_root))
    get_settings.cache_clear()

    try:
        dataset = generate_synthetic_benchmark_dataset(n_subjects=24, seed=42, days_per_subject=8)
        manifest = train_and_evaluate_models(
            dataset=dataset,
            model_version="test-v1",
            seed=42,
            model_artifacts_root=model_root,
            eval_artifacts_root=eval_root,
            db=db_session,
        )

        # Verify all 3 models trained, evaluated, and serialized
        assert set(manifest["models"].keys()) == {"logistic_regression", "random_forest", "xgboost"}
        assert manifest["selected_model_key"] in manifest["models"]

        for model_key, entry in manifest["models"].items():
            metrics = entry["metrics"]
            for req_metric in (
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "pr_auc",
                "specificity",
                "brier_score",
                "confusion_matrix",
            ):
                assert req_metric in metrics
            assert Path(entry["artifact_path"]).exists()

        # Verify all required plots exist
        for req_plot in (
            "roc_curves",
            "pr_curves",
            "confusion_matrices",
            "model_comparison",
            "feature_importance_logistic_regression",
            "feature_importance_random_forest",
            "feature_importance_xgboost",
        ):
            assert req_plot in manifest["plots"]
            assert Path(manifest["plots"][req_plot]).exists()

        # Verify ModelMetadata DB registration
        db_models = db_session.query(ModelMetadata).all()
        assert len(db_models) == 3
        assert sum(1 for m in db_models if m.is_active) == 1

        # 1. GET /api/model/info
        info_resp = client.get("/api/model/info")
        assert info_resp.status_code == 200
        info_body = info_resp.json()
        assert info_body["model_version"] == "test-v1"
        assert info_body["study_design"] == "cross_sectional_synthetic_benchmark"
        assert "cgm_diagnosis_notice" in info_body["research_constraints"]

        # 2. GET /api/model/metrics
        metrics_resp = client.get("/api/model/metrics")
        assert metrics_resp.status_code == 200
        metrics_body = metrics_resp.json()
        assert metrics_body["selected_model_key"] == manifest["selected_model_key"]
        assert "xgboost" in metrics_body["models"]

        # 3. Sync simulated patient CGM first, then run POST /api/prediction/predict by patient_id
        sync_resp = client.post(
            "/api/cgm/sync",
            json={
                "mode": "simulated",
                "patient_id": "pred_patient_01",
                "count": 120,
                "profile": "t2dm_early",
                "seed": 99,
            },
        )
        assert sync_resp.status_code == 200

        pred_resp = client.post(
            "/api/prediction/predict",
            json={
                "patient_id": "pred_patient_01",
                "clinical_features": {"age": 55, "bmi": 29.4, "family_history_diabetes": True},
            },
        )
        assert pred_resp.status_code == 200
        pred_body = pred_resp.json()
        assert pred_body["predicted_risk_category"] in {"low", "moderate", "high"}
        assert 0.0 <= pred_body["model_probability"] <= 1.0
        assert pred_body["input_data_quality"]["is_simulated_input"] is True
        assert "hba1c_percent" in pred_body["input_data_quality"]["missing_clinical_fields"]
        assert "calibration_disclaimer" in pred_body
        assert pred_body["prediction_id"] is not None

        # 4. Inline CGM prediction without DB patient
        start = datetime(2026, 11, 10, 0, 0, tzinfo=timezone.utc)
        inline_points = [
            {
                "recorded_at": (start + timedelta(minutes=15 * i)).isoformat(),
                "glucose_mg_dl": 95.0 + (10.0 if i % 8 == 0 else 0.0),
            }
            for i in range(60)
        ]
        inline_resp = client.post(
            "/api/prediction/predict",
            json={
                "cgm_readings": inline_points,
                "clinical_features": {"age": 34, "bmi": 22.1},
                "persist_result": False,
            },
        )
        assert inline_resp.status_code == 200
        assert inline_resp.json()["prediction_id"] is None

        # 5. GET /api/prediction/history and GET /api/prediction/latest
        hist_resp = client.get("/api/prediction/history", params={"patient_id": "pred_patient_01"})
        assert hist_resp.status_code == 200
        assert hist_resp.json()["total"] == 1

        latest_resp = client.get("/api/prediction/latest", params={"patient_id": "pred_patient_01"})
        assert latest_resp.status_code == 200
        assert latest_resp.json()["count"] == 1
        assert latest_resp.json()["predictions"][0]["patient_id"] == "pred_patient_01"
    finally:
        get_settings.cache_clear()
