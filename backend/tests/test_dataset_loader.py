"""Tests for the configurable clinical dataset loader and validation."""

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy.orm import Session

from app.models import ClinicalMeasurement, Patient
from app.schemas.dataset import DatasetMappingConfig
from app.services.dataset_loader import ClinicalDatasetLoader, get_preset_mapping


def test_import_shanghai_t2dm_sample_preserves_labels_and_nulls(db_session: Session) -> None:
    """Verify ShanghaiT2DM sample import preserves confirmed labels and never fabricates missing labs."""
    sample_path = Path(__file__).resolve().parents[1] / "datasets" / "shanghai_t2dm_sample.csv"
    df = pd.read_csv(sample_path)
    mapping = get_preset_mapping("ShanghaiT2DM")
    assert mapping is not None

    loader = ClinicalDatasetLoader()
    response = loader.import_dataframe(db_session, df, mapping)

    assert response.status == "success"
    assert response.patients_upserted == 3
    assert response.cgm_records_persisted == 4
    assert response.preserved_label_counts["T2DM"] >= 1
    assert response.preserved_label_counts["Prediabetes"] == 1
    assert response.preserved_label_counts["Normal"] == 1

    # Check SH_DEMO_1002 had missing 2-hour postprandial glucose -> must remain None
    p2 = db_session.query(Patient).filter(Patient.external_patient_id == "SH_DEMO_1002").one()
    assert p2.confirmed_diagnosis == "Prediabetes"
    assert p2.label_confirmed is True
    cm2 = (
        db_session.query(ClinicalMeasurement)
        .filter(ClinicalMeasurement.patient_id == p2.id)
        .one()
    )
    assert cm2.hba1c_percent == pytest.approx(5.9)
    assert cm2.postprandial_2h_glucose_mg_dl is None


def test_custom_dataset_schema_mapping_with_mmol_conversion(db_session: Session) -> None:
    """Verify custom column mapping and mmol/L to mg/dL conversion."""
    custom_df = pd.DataFrame(
        [
            {
                "subject_code": "EXT_99",
                "fpg_mmol": 7.2,
                "a1c": 6.8,
                "group": "Case_T2D",
                "custom_biomarker": 42.5,
            }
        ]
    )
    mapping = DatasetMappingConfig(
        dataset_name="CustomCohort",
        patient_id_column="subject_code",
        clinical_column_map={
            "fpg_mmol": "fasting_glucose_mg_dl",
            "a1c": "hba1c_percent",
        },
        clinical_units={"fpg_mmol": "mmol/L"},
        diagnosis_column="group",
        label_value_map={"Case_T2D": "T2DM"},
        label_definitions={"T2DM": "Custom cohort confirmed T2DM."},
        is_confirmed_clinical_dataset=True,
        is_simulated_source=False,
    )

    loader = ClinicalDatasetLoader()
    resp = loader.import_dataframe(db_session, custom_df, mapping)

    assert resp.patients_upserted == 1
    assert "custom_biomarker" in resp.unmapped_columns
    p = db_session.query(Patient).filter(Patient.external_patient_id == "EXT_99").one()
    cm = p.clinical_measurements[0]
    assert cm.fasting_glucose_mg_dl == pytest.approx(7.2 * 18.0182, abs=0.05)
    assert cm.original_label_value == "Case_T2D"
    assert cm.confirmed_label == "T2DM"
    assert cm.extra_measurements["custom_biomarker"] == pytest.approx(42.5)


def test_reject_simulated_data_as_confirmed_diagnosis(db_session: Session) -> None:
    """Simulated datasets must never be accepted as confirmed diabetes diagnoses."""
    df = pd.DataFrame([{"pid": "SIM_1", "diag": "T2DM"}])
    bad_mapping = DatasetMappingConfig(
        dataset_name="InvalidSimDataset",
        patient_id_column="pid",
        diagnosis_column="diag",
        is_confirmed_clinical_dataset=True,
        is_simulated_source=True,
    )
    loader = ClinicalDatasetLoader()
    with pytest.raises(ValueError, match="Simulated CGM data cannot be imported as confirmed"):
        loader.import_dataframe(db_session, df, bad_mapping)
