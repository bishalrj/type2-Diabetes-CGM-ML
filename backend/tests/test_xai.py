"""Integration and unit tests for SHAP, LIME, XAI comparison, caching, and clinical interpretation."""

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.config import get_settings
from app.ml.dataset_builder import generate_synthetic_benchmark_dataset
from app.ml.trainer import train_and_evaluate_models
from app.ml.xai_clinical_interpreter import build_clinical_interpretation


def test_clinical_interpreter_non_causal_and_non_diagnostic() -> None:
    """Verify clinical interpretation reflects actual directions without diagnostic/causal claims."""
    interp = build_clinical_interpretation(
        positive_contributions=[
            {"feature": "cv_glucose", "raw_value": 32.4},
            {"feature": "tar_above_180_pct", "raw_value": 24.5},
        ],
        negative_contributions=[
            {"feature": "tir_70_180_pct", "raw_value": 74.0},
        ],
        predicted_risk_category="high",
        model_probability=0.81,
        method_name="SHAP",
    )

    text = interp["summary"].lower()
    assert "cv%" in text or "variability" in text
    assert "above 180" in text
    assert "time in range" in text
    assert "not constitute a medical diagnosis" in interp["clinical_disclaimer"].lower()
    assert "causal" in interp["non_causal_notice"].lower()


def test_xai_global_local_shap_lime_and_comparison_endpoints(
    client: TestClient,
    db_session: Session,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """End-to-end verification of SHAP, LIME, comparison, plot generation, and caching."""
    model_root = tmp_path / "models"
    eval_root = tmp_path / "evaluation"
    xai_root = tmp_path / "xai"

    monkeypatch.setenv("MODEL_ARTIFACTS_DIR", str(model_root))
    monkeypatch.setenv("EVALUATION_ARTIFACTS_DIR", str(eval_root))
    monkeypatch.setenv("XAI_ARTIFACTS_DIR", str(xai_root))
    monkeypatch.setenv("LIME_NUM_SAMPLES", "250")
    monkeypatch.setenv("XAI_SHAP_BACKGROUND_SAMPLES", "30")
    get_settings.cache_clear()

    try:
        dataset = generate_synthetic_benchmark_dataset(n_subjects=20, seed=42, days_per_subject=4)
        manifest = train_and_evaluate_models(
            dataset=dataset,
            model_version="xai-test-v1",
            seed=42,
            model_artifacts_root=model_root,
            eval_artifacts_root=eval_root,
            db=db_session,
        )
        assert Path(manifest["background_data_path"]).exists()

        # 1. GET /api/xai/global (first call computes, second call hits cache)
        global_resp = client.get("/api/xai/global")
        assert global_resp.status_code == 200
        g_body = global_resp.json()
        assert g_body["cache_hit"] is False
        assert len(g_body["top_features"]) > 0
        assert Path(g_body["plots"]["shap_summary_bar"]).exists()
        assert Path(g_body["plots"]["shap_beeswarm"]).exists()

        global_cached_resp = client.get("/api/xai/global")
        assert global_cached_resp.status_code == 200
        assert global_cached_resp.json()["cache_hit"] is True

        # 2. Also verify global SHAP works for LinearExplainer (Logistic Regression) & XGBoost
        lr_global_resp = client.get("/api/xai/global", params={"model_key": "logistic_regression"})
        assert lr_global_resp.status_code == 200
        assert lr_global_resp.json()["explainer_type"] == "LinearExplainer"

        xgb_global_resp = client.get("/api/xai/global", params={"model_key": "xgboost"})
        assert xgb_global_resp.status_code == 200
        assert xgb_global_resp.json()["explainer_type"] in {"TreeExplainer", "XGBoostNativeTreeSHAP"}

        # 3. Create CGM patient & persisted prediction
        sync_resp = client.post(
            "/api/cgm/sync",
            json={
                "mode": "simulated",
                "patient_id": "xai_patient_01",
                "count": 96,
                "profile": "t2dm_early",
                "seed": 12,
            },
        )
        assert sync_resp.status_code == 200

        pred_resp = client.post(
            "/api/prediction/predict",
            json={
                "patient_id": "xai_patient_01",
                "clinical_features": {"age": 58, "bmi": 30.2, "family_history_diabetes": True},
            },
        )
        assert pred_resp.status_code == 200
        prediction_id = pred_resp.json()["prediction_id"]
        assert prediction_id is not None

        # 4. POST /api/xai/shap/{prediction_id}
        shap_resp = client.post(f"/api/xai/shap/{prediction_id}")
        assert shap_resp.status_code == 200
        s_body = shap_resp.json()
        assert s_body["cache_hit"] is False
        assert s_body["prediction_id"] == prediction_id
        assert len(s_body["all_feature_contributions"]) > 0
        assert Path(s_body["plots"]["shap_waterfall"]).exists()
        assert Path(s_body["plots"]["shap_contributions_bar"]).exists()
        assert "clinical_disclaimer" in s_body["clinical_interpretation"]

        # Second call uses DB/artifact cache
        shap_cached = client.post(f"/api/xai/shap/{prediction_id}")
        assert shap_cached.status_code == 200
        assert shap_cached.json()["cache_hit"] is True

        # 5. POST /api/xai/lime/{prediction_id}
        lime_resp = client.post(f"/api/xai/lime/{prediction_id}")
        assert lime_resp.status_code == 200
        l_body = lime_resp.json()
        assert l_body["cache_hit"] is False
        assert l_body["num_samples_used"] == 250
        assert len(l_body["most_influential_features"]) > 0
        assert Path(l_body["plots"]["lime_explanation"]).exists()
        assert "confidence_note" in l_body

        lime_cached = client.post(f"/api/xai/lime/{prediction_id}")
        assert lime_cached.status_code == 200
        assert lime_cached.json()["cache_hit"] is True

        # 6. GET /api/xai/comparison/{prediction_id}
        comp_resp = client.get(f"/api/xai/comparison/{prediction_id}", params={"top_k": 10})
        assert comp_resp.status_code == 200
        c_body = comp_resp.json()
        assert c_body["consistency_level"] in {"high", "moderate", "low"}
        assert len(c_body["why_shap_and_lime_differ"]) >= 3
        assert len(c_body["feature_comparison"]) > 0

        # 7. Missing prediction_id returns 404
        not_found = client.post("/api/xai/shap/999999")
        assert not_found.status_code == 404
    finally:
        get_settings.cache_clear()
