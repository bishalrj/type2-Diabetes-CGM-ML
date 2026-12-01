"""Configurable loader and validator for public Type-2 Diabetes research datasets."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sqlalchemy.orm import Session

from app.models.clinical_measurement import ClinicalMeasurement
from app.models.patient import Patient
from app.schemas.dataset import (
    ClinicalDatasetImportResponse,
    ClinicalRecordValidationIssue,
    DatasetMappingConfig,
)
from app.services.preprocessing import CGMPreprocessor
from app.utils.datetime_utils import parse_timestamp_utc
from app.utils.glucose_units import convert_to_mg_dl

logger = logging.getLogger(__name__)


# Plausible physiological bounds for clinical lab validation (do not fabricate missing values)
CLINICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "bmi": (8.0, 90.0),
    "hba1c_percent": (2.5, 25.0),
    "fasting_glucose_mg_dl": (20.0, 1000.0),
    "postprandial_2h_glucose_mg_dl": (20.0, 1200.0),
    "fasting_insulin_uiu_ml": (0.1, 500.0),
    "homa_ir": (0.05, 100.0),
    "systolic_bp": (50.0, 280.0),
    "diastolic_bp": (30.0, 180.0),
    "total_cholesterol_mg_dl": (40.0, 1000.0),
    "triglycerides_mg_dl": (15.0, 3000.0),
    "hdl_mg_dl": (5.0, 200.0),
    "ldl_mg_dl": (10.0, 600.0),
    "diabetes_duration_years": (0.0, 100.0),
}

PRESET_MAPPINGS: dict[str, DatasetMappingConfig] = {
    "ShanghaiT2DM": DatasetMappingConfig(
        dataset_name="ShanghaiT2DM",
        description=(
            "Shanghai Type-2 Diabetes CGM & Clinical Summary dataset mapping "
            "(supports variable clinical column names and mmol/L or mg/dL glucose)."
        ),
        patient_id_column="Patient Number",
        timestamp_column="Date",
        cgm_glucose_column="CGM (mg / dl)",
        cgm_unit="mg/dL",
        source_device="FreeStyle Libre (ShanghaiT2DM)",
        age_column="Age (years)",
        sex_column="Gender (Female=1, Male=2)",
        clinical_column_map={
            "BMI (kg/m2)": "bmi",
            "HbA1c (mmol/mol)": "hba1c_mmol_mol",
            "HbA1c (%)": "hba1c_percent",
            "Fasting Plasma Glucose (mg/dl)": "fasting_glucose_mg_dl",
            "2-hour Postprandial Plasma Glucose (mg/dl)": "postprandial_2h_glucose_mg_dl",
            "Fasting C-peptide (nmol/L)": "fasting_c_peptide_nmol_l",
            "Fasting Insulin (pmol/L)": "fasting_insulin_pmol_l",
            "HOMA-IR": "homa_ir",
            "Total Cholesterol (mmol/L)": "total_cholesterol_mmol_l",
            "Triglycerides (mmol/L)": "triglycerides_mmol_l",
            "HDL-C (mmol/L)": "hdl_mmol_l",
            "LDL-C (mmol/L)": "ldl_mmol_l",
            "Duration of Diabetes (years)": "diabetes_duration_years",
        },
        diagnosis_column="Diagnosis",
        label_value_map={
            "T2DM": "T2DM",
            "Type 2 Diabetes": "T2DM",
            "2": "T2DM",
            "Prediabetes": "Prediabetes",
            "IGT": "Prediabetes",
            "IFG": "Prediabetes",
            "Normal": "Normal",
            "Healthy": "Normal",
            "0": "Normal",
        },
        label_definitions={
            "T2DM": "Clinically confirmed Type-2 Diabetes Mellitus (ShanghaiT2DM cohort WHO/ADA criteria).",
            "Prediabetes": "Impaired Glucose Tolerance / Impaired Fasting Glucose confirmed in cohort metadata.",
            "Normal": "Normoglycemic control participant confirmed in cohort metadata.",
        },
        default_label_definition="Confirmed clinical cohort label from ShanghaiT2DM dataset.",
        is_confirmed_clinical_dataset=True,
        is_simulated_source=False,
    )
}


def get_preset_mapping(name: str) -> Optional[DatasetMappingConfig]:
    """Return a built-in dataset mapping configuration by name (case-insensitive)."""
    for key, config in PRESET_MAPPINGS.items():
        if key.lower() == name.strip().lower():
            return config
    return None


def load_mapping_from_file(mapping_path: Path) -> DatasetMappingConfig:
    """Load a DatasetMappingConfig from a JSON file."""
    data = json.loads(mapping_path.read_text(encoding="utf-8"))
    return DatasetMappingConfig(**data)


class ClinicalDatasetLoader:
    """
    Validates, maps, and imports Type-2 Diabetes research datasets into PostgreSQL/SQLAlchemy
    while preserving confirmed clinical labels and never fabricating missing measurements.
    """

    CANONICAL_CLINICAL_FIELDS = {
        "bmi",
        "hba1c_percent",
        "fasting_glucose_mg_dl",
        "postprandial_2h_glucose_mg_dl",
        "fasting_insulin_uiu_ml",
        "homa_ir",
        "systolic_bp",
        "diastolic_bp",
        "total_cholesterol_mg_dl",
        "triglycerides_mg_dl",
        "hdl_mg_dl",
        "ldl_mg_dl",
        "diabetes_duration_years",
    }

    @staticmethod
    def read_dataframe(file_bytes: bytes, filename: str) -> pd.DataFrame:
        """Read CSV, TSV, or Excel file bytes into a Pandas DataFrame."""
        suffix = Path(filename).suffix.lower()
        buffer = io.BytesIO(file_bytes)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(buffer)
        if suffix == ".tsv":
            return pd.read_csv(buffer, sep="\t")
        if suffix == ".csv":
            return pd.read_csv(buffer)
        raise ValueError(f"Unsupported dataset file format: {suffix}. Use CSV, TSV, or XLSX.")

    @staticmethod
    def _safe_float(value: Any) -> Optional[float]:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        text = str(value).strip()
        if text == "" or text.lower() in {"na", "nan", "null", "none", "n/a", "-", "/"}:
            return None
        try:
            parsed = float(text)
            return None if pd.isna(parsed) else parsed
        except ValueError:
            return None

    def import_dataframe(
        self,
        db: Session,
        df: pd.DataFrame,
        mapping: DatasetMappingConfig,
        ingest_cgm_if_present: bool = True,
    ) -> ClinicalDatasetImportResponse:
        """
        Validate and persist clinical measurements (and optional CGM rows) from a DataFrame.
        Enforces strict isolation between simulated CGM data and confirmed diabetes diagnoses.
        """
        if mapping.is_simulated_source and mapping.is_confirmed_clinical_dataset:
            raise ValueError(
                "Simulated CGM data cannot be imported as confirmed diabetes diagnoses."
            )

        if df.empty:
            return ClinicalDatasetImportResponse(
                status="empty",
                dataset_name=mapping.dataset_name,
                rows_read=0,
                patients_upserted=0,
                clinical_records_created=0,
                cgm_records_persisted=0,
            )

        df = df.copy()
        df.columns = [str(c).strip() for c in df.columns]
        available_cols = set(df.columns)

        if mapping.patient_id_column not in available_cols:
            raise ValueError(
                f"Configured patient_id_column '{mapping.patient_id_column}' not found in dataset columns: "
                f"{sorted(available_cols)}"
            )

        configured_cols = {mapping.patient_id_column}
        for opt_col in (
            mapping.timestamp_column,
            mapping.cgm_glucose_column,
            mapping.age_column,
            mapping.sex_column,
            mapping.diagnosis_column,
        ):
            if opt_col:
                configured_cols.add(opt_col)
        configured_cols.update(mapping.clinical_column_map.keys())

        missing_configured = sorted(c for c in configured_cols if c not in available_cols)
        unmapped_columns = sorted(c for c in available_cols if c not in configured_cols)

        validation_issues: list[ClinicalRecordValidationIssue] = []
        preserved_label_counts: dict[str, int] = {}
        patients_cache: dict[str, Patient] = {}
        clinical_records_created = 0
        cgm_rows_buffer: list[dict[str, Any]] = []

        for row_idx, row in df.iterrows():
            raw_pid = row.get(mapping.patient_id_column)
            if raw_pid is None or pd.isna(raw_pid) or str(raw_pid).strip() == "":
                validation_issues.append(
                    ClinicalRecordValidationIssue(
                        row_index=int(row_idx),
                        field=mapping.patient_id_column,
                        issue="Missing patient identifier; row skipped.",
                        raw_value=None,
                    )
                )
                continue

            ext_pid = str(raw_pid).strip()

            # Resolve confirmed clinical label only when dataset is confirmed & non-simulated
            raw_label_val: Optional[str] = None
            confirmed_label: Optional[str] = None
            original_def: Optional[str] = None
            is_confirmed = False

            if mapping.diagnosis_column and mapping.diagnosis_column in available_cols:
                raw_lbl = row.get(mapping.diagnosis_column)
                if raw_lbl is not None and not pd.isna(raw_lbl) and str(raw_lbl).strip() != "":
                    raw_label_val = str(raw_lbl).strip()
                    if mapping.is_simulated_source or not mapping.is_confirmed_clinical_dataset:
                        validation_issues.append(
                            ClinicalRecordValidationIssue(
                                row_index=int(row_idx),
                                patient_id=ext_pid,
                                field=mapping.diagnosis_column,
                                issue="Simulated/unconfirmed source label ignored for confirmed diagnosis.",
                                raw_value=raw_label_val,
                            )
                        )
                    else:
                        confirmed_label = mapping.label_value_map.get(raw_label_val, raw_label_val)
                        original_def = (
                            mapping.label_definitions.get(confirmed_label)
                            or mapping.label_definitions.get(raw_label_val)
                            or mapping.default_label_definition
                        )
                        is_confirmed = True
                        preserved_label_counts[confirmed_label] = (
                            preserved_label_counts.get(confirmed_label, 0) + 1
                        )

            # Parse demographics without fabrication
            age_val: Optional[int] = None
            if mapping.age_column and mapping.age_column in available_cols:
                parsed_age = self._safe_float(row.get(mapping.age_column))
                if parsed_age is not None:
                    if 0 <= parsed_age <= 125:
                        age_val = int(round(parsed_age))
                    else:
                        validation_issues.append(
                            ClinicalRecordValidationIssue(
                                row_index=int(row_idx),
                                patient_id=ext_pid,
                                field=mapping.age_column,
                                issue="Age out of plausible range [0, 125]; omitted.",
                                raw_value=parsed_age,
                            )
                        )

            sex_val: Optional[str] = None
            if mapping.sex_column and mapping.sex_column in available_cols:
                raw_sex = row.get(mapping.sex_column)
                if raw_sex is not None and not pd.isna(raw_sex) and str(raw_sex).strip() != "":
                    sex_text = str(raw_sex).strip()
                    # Preserve standard coding or human-readable value
                    if sex_text == "1":
                        sex_val = "Female (1)"
                    elif sex_text == "2":
                        sex_val = "Male (2)"
                    else:
                        sex_val = sex_text

            # Upsert Patient
            patient = patients_cache.get(ext_pid)
            if patient is None:
                patient = (
                    db.query(Patient)
                    .filter(Patient.external_patient_id == ext_pid)
                    .one_or_none()
                )
            if patient is None:
                patient = Patient(
                    external_patient_id=ext_pid,
                    source_dataset=mapping.dataset_name,
                    is_synthetic=mapping.is_simulated_source,
                    age=age_val,
                    sex=sex_val,
                    confirmed_diagnosis=confirmed_label if is_confirmed else None,
                    original_label_definition=original_def if is_confirmed else None,
                    label_confirmed=is_confirmed,
                )
                db.add(patient)
                db.flush()
            else:
                if age_val is not None and patient.age is None:
                    patient.age = age_val
                if sex_val is not None and patient.sex is None:
                    patient.sex = sex_val
                if is_confirmed and not mapping.is_simulated_source:
                    patient.confirmed_diagnosis = confirmed_label
                    patient.original_label_definition = original_def
                    patient.label_confirmed = True

            patients_cache[ext_pid] = patient

            # Extract clinical measurements (leave absent fields as None)
            clinical_kwargs: dict[str, Any] = {}
            extra_measurements: dict[str, Any] = {}

            for source_col, target_field in mapping.clinical_column_map.items():
                if source_col not in available_cols:
                    continue
                val = self._safe_float(row.get(source_col))
                if val is None:
                    continue

                # Convert glucose clinical values if column or canonical field unit is mmol/L
                unit_override = mapping.clinical_units.get(source_col) or mapping.clinical_units.get(
                    target_field
                )
                if unit_override:
                    val = convert_to_mg_dl(val, unit_override)

                if target_field in self.CANONICAL_CLINICAL_FIELDS:
                    bounds = CLINICAL_BOUNDS.get(target_field)
                    if bounds and not (bounds[0] <= val <= bounds[1]):
                        validation_issues.append(
                            ClinicalRecordValidationIssue(
                                row_index=int(row_idx),
                                patient_id=ext_pid,
                                field=source_col,
                                issue=f"Value {val} outside plausible bounds {bounds}; omitted.",
                                raw_value=val,
                            )
                        )
                        continue
                    clinical_kwargs[target_field] = val
                else:
                    extra_measurements[target_field] = val

            # Store unmapped non-null columns as extra_measurements without fabrication
            for ucol in unmapped_columns:
                raw_uval = row.get(ucol)
                if raw_uval is not None and not pd.isna(raw_uval) and str(raw_uval).strip() != "":
                    extra_measurements[ucol] = (
                        raw_uval.item() if hasattr(raw_uval, "item") else raw_uval
                    )

            measured_at = None
            if mapping.timestamp_column and mapping.timestamp_column in available_cols:
                measured_at = parse_timestamp_utc(row.get(mapping.timestamp_column))

            if clinical_kwargs or is_confirmed or extra_measurements:
                # Avoid creating duplicate identical baseline clinical rows for multi-row CGM+clinical files
                has_clinical_labs = bool(clinical_kwargs)
                existing_clinical = None
                if not has_clinical_labs and is_confirmed:
                    existing_clinical = (
                        db.query(ClinicalMeasurement)
                        .filter(
                            ClinicalMeasurement.patient_id == patient.id,
                            ClinicalMeasurement.dataset_name == mapping.dataset_name,
                        )
                        .first()
                    )

                if existing_clinical is None:
                    clinical_record = ClinicalMeasurement(
                        patient_id=patient.id,
                        measured_at=measured_at,
                        dataset_name=mapping.dataset_name,
                        confirmed_label=confirmed_label if is_confirmed else None,
                        original_label_value=raw_label_val if is_confirmed else None,
                        original_label_definition=original_def if is_confirmed else None,
                        is_confirmed_diagnosis=is_confirmed,
                        extra_measurements=extra_measurements or None,
                        **clinical_kwargs,
                    )
                    db.add(clinical_record)
                    clinical_records_created += 1

            # Buffer CGM reading if CGM columns are present
            if (
                ingest_cgm_if_present
                and mapping.timestamp_column
                and mapping.cgm_glucose_column
                and mapping.timestamp_column in available_cols
                and mapping.cgm_glucose_column in available_cols
            ):
                cgm_rows_buffer.append(
                    {
                        "patient_id": ext_pid,
                        "recorded_at": row.get(mapping.timestamp_column),
                        "glucose_mg_dl": row.get(mapping.cgm_glucose_column),
                        "raw_unit": mapping.cgm_unit,
                        "source_device": mapping.source_device,
                        "data_source": "clinical_dataset",
                        "is_simulated": mapping.is_simulated_source,
                    }
                )

        db.commit()

        cgm_persisted = 0
        if cgm_rows_buffer:
            from app.services.cgm_service import CGMService

            preprocessor = CGMPreprocessor()
            preprocessed = preprocessor.preprocess_records(
                cgm_rows_buffer,
                default_source_device=mapping.source_device,
                default_data_source="clinical_dataset",
                default_unit=mapping.cgm_unit,
                is_simulated=mapping.is_simulated_source,
            )
            persisted, _ = CGMService.persist_preprocessed_readings(
                db=db,
                clean_records=preprocessed.clean_records,
                source_dataset=mapping.dataset_name,
            )
            cgm_persisted = persisted

        return ClinicalDatasetImportResponse(
            status="success",
            dataset_name=mapping.dataset_name,
            rows_read=len(df),
            patients_upserted=len(patients_cache),
            clinical_records_created=clinical_records_created,
            cgm_records_persisted=cgm_persisted,
            unmapped_columns=unmapped_columns,
            missing_configured_columns=missing_configured,
            validation_issues=validation_issues,
            preserved_label_counts=preserved_label_counts,
        )
