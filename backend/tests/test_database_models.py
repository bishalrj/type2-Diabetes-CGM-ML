"""Database ORM model tests covering all 5 required tables and relationships."""

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import (
    CGMReading,
    ClinicalMeasurement,
    ModelMetadata,
    Patient,
    PredictionHistory,
)


def test_all_models_crud_and_relationships(db_session: Session) -> None:
    """Verify Patient, CGMReading, ClinicalMeasurement, ModelMetadata, and PredictionHistory."""
    patient = Patient(
        external_patient_id="SUBJ_001",
        source_dataset="ShanghaiT2DM",
        is_synthetic=False,
        age=52,
        sex="Female (1)",
        confirmed_diagnosis="T2DM",
        original_label_definition="Confirmed T2DM via OGTT/HbA1c.",
        label_confirmed=True,
    )
    db_session.add(patient)
    db_session.flush()

    reading = CGMReading(
        patient_id=patient.id,
        recorded_at=datetime(2026, 11, 1, 8, 0, tzinfo=timezone.utc),
        glucose_mg_dl=162.5,
        raw_glucose_value=162.5,
        raw_unit="mg/dL",
        source_device="FreeStyle Libre",
        data_source="clinical_dataset",
        is_simulated=False,
        is_valid=True,
    )
    clinical = ClinicalMeasurement(
        patient_id=patient.id,
        dataset_name="ShanghaiT2DM",
        bmi=26.8,
        hba1c_percent=7.4,
        fasting_glucose_mg_dl=142.0,
        postprandial_2h_glucose_mg_dl=None,  # Intentionally missing, must stay None
        confirmed_label="T2DM",
        original_label_value="T2DM",
        original_label_definition="Confirmed T2DM via OGTT/HbA1c.",
        is_confirmed_diagnosis=True,
    )
    model_meta = ModelMetadata(
        model_name="t2d_cgm_xgb",
        model_version="1.0.0",
        algorithm="XGBoostClassifier",
        framework="scikit-learn",
        feature_names=["mean_glucose", "cv_percent", "tir_70_180"],
        metrics={"auroc": 0.91, "f1": 0.86},
        explainability_method="SHAP",
        is_active=True,
    )
    db_session.add_all([reading, clinical, model_meta])
    db_session.flush()

    prediction = PredictionHistory(
        patient_id=patient.id,
        model_id=model_meta.id,
        predicted_class="T2DM",
        risk_probability=0.84,
        risk_tier="high",
        feature_snapshot={"mean_glucose": 162.5, "cv_percent": 31.2},
        explanation_summary={"top_features": [{"feature": "mean_glucose", "shap": 0.42}]},
        is_simulated_input=False,
    )
    db_session.add(prediction)
    db_session.commit()

    fetched_patient = (
        db_session.query(Patient).filter(Patient.external_patient_id == "SUBJ_001").one()
    )
    assert len(fetched_patient.cgm_readings) == 1
    assert len(fetched_patient.clinical_measurements) == 1
    assert fetched_patient.clinical_measurements[0].postprandial_2h_glucose_mg_dl is None
    assert len(fetched_patient.predictions) == 1
    assert fetched_patient.predictions[0].model.model_name == "t2d_cgm_xgb"
