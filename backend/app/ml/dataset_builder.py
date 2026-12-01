"""Dataset assembly for patient-wise, leakage-free supervised ML training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.ml.feature_engineering import ALL_MODEL_FEATURE_NAMES, CGMFeatureExtractor
from app.models.cgm_reading import CGMReading
from app.models.clinical_measurement import ClinicalMeasurement
from app.models.patient import Patient


@dataclass
class PreparedTrainingDataset:
    """Feature matrix, binary labels, patient grouping IDs, and provenance metadata."""

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    feature_names: list[str]
    dataset_name: str
    dataset_version: str
    study_design: str
    prediction_scope: str
    positive_label_definition: str
    negative_label_definition: str
    n_subjects: int
    n_windows: int
    positive_count: int
    negative_count: int


def build_training_dataset_from_db(
    db: Session,
    positive_labels: tuple[str, ...] = ("T2DM", "Prediabetes"),
    negative_labels: tuple[str, ...] = ("Normal",),
    window_hours: int = 24,
    min_readings_per_window: int = 12,
) -> PreparedTrainingDataset:
    """
    Assemble leakage-free non-overlapping CGM window features from confirmed clinical subjects
    stored in the database. Strictly excludes simulated CGM readings and unconfirmed labels.
    """
    patients = (
        db.query(Patient)
        .filter(Patient.label_confirmed.is_(True), Patient.is_synthetic.is_(False))
        .all()
    )

    extractor = CGMFeatureExtractor()
    rows: list[dict[str, Any]] = []
    labels: list[int] = []
    groups: list[str] = []
    datasets_seen: set[str] = set()

    for patient in patients:
        diag = (patient.confirmed_diagnosis or "").strip()
        if diag in positive_labels:
            target = 1
        elif diag in negative_labels:
            target = 0
        else:
            continue

        readings = (
            db.query(CGMReading)
            .filter(
                CGMReading.patient_id == patient.id,
                CGMReading.is_simulated.is_(False),
                CGMReading.is_valid.is_(True),
            )
            .order_by(CGMReading.recorded_at.asc())
            .all()
        )
        if not readings:
            continue

        latest_clin: ClinicalMeasurement | None = (
            db.query(ClinicalMeasurement)
            .filter(
                ClinicalMeasurement.patient_id == patient.id,
                ClinicalMeasurement.is_confirmed_diagnosis.is_(True),
            )
            .order_by(ClinicalMeasurement.id.desc())
            .first()
        )
        extra = (latest_clin.extra_measurements or {}) if latest_clin else {}
        clinical_inputs = {
            "age": patient.age,
            "bmi": latest_clin.bmi if latest_clin else None,
            "hba1c_percent": latest_clin.hba1c_percent if latest_clin else None,
            "systolic_bp": latest_clin.systolic_bp if latest_clin else None,
            "diastolic_bp": latest_clin.diastolic_bp if latest_clin else None,
            "family_history_diabetes": extra.get("family_history_diabetes"),
            "hypertension_history": extra.get("hypertension_history"),
            "gestational_diabetes_history": extra.get("gestational_diabetes_history"),
            "fasting_glucose_mg_dl": latest_clin.fasting_glucose_mg_dl if latest_clin else None,
        }

        cgm_dicts = [
            {"recorded_at": r.recorded_at, "glucose_mg_dl": r.glucose_mg_dl} for r in readings
        ]
        windows = extractor.extract_non_overlapping_windows(
            readings=cgm_dicts,
            clinical_inputs=clinical_inputs,
            window_hours=window_hours,
            min_readings_per_window=min_readings_per_window,
        )
        for win in windows:
            rows.append({col: win.features.get(col) for col in ALL_MODEL_FEATURE_NAMES})
            labels.append(target)
            groups.append(patient.external_patient_id)
            if patient.source_dataset:
                datasets_seen.add(patient.source_dataset)

    if not rows:
        raise ValueError(
            "No confirmed clinical CGM subjects found in database. Import a labeled clinical "
            "dataset (e.g., ShanghaiT2DM) or run with --source demo for the synthetic benchmark."
        )

    X_df = pd.DataFrame(rows, columns=ALL_MODEL_FEATURE_NAMES, dtype=float)
    y_arr = np.asarray(labels, dtype=int)
    groups_arr = np.asarray(groups, dtype=str)

    return PreparedTrainingDataset(
        X=X_df,
        y=y_arr,
        groups=groups_arr,
        feature_names=list(ALL_MODEL_FEATURE_NAMES),
        dataset_name=", ".join(sorted(datasets_seen)) or "ConfirmedClinicalDB",
        dataset_version="db-snapshot-v1",
        study_design="cross_sectional_clinical_cohort",
        prediction_scope="classification_of_existing_clinical_label",
        positive_label_definition=f"Confirmed diagnosis in {positive_labels}",
        negative_label_definition=f"Confirmed diagnosis in {negative_labels}",
        n_subjects=len(set(groups)),
        n_windows=len(y_arr),
        positive_count=int(np.sum(y_arr == 1)),
        negative_count=int(np.sum(y_arr == 0)),
    )


def generate_synthetic_benchmark_dataset(
    n_subjects: int = 120,
    seed: int = 42,
    days_per_subject: int = 8,
) -> PreparedTrainingDataset:
    """
    Generate a reproducible cross-sectional synthetic benchmark dataset for pipeline
    verification and model comparison when external clinical cohorts are not yet loaded.
    Explicitly marked as synthetic benchmark data (not real clinical evidence).
    """
    rng = np.random.default_rng(seed)
    extractor = CGMFeatureExtractor()

    rows: list[dict[str, Any]] = []
    labels: list[int] = []
    groups: list[str] = []

    base_start = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)

    for subj_idx in range(n_subjects):
        # Balance 50% dysglycemic (prediabetes / early T2D), 50% normoglycemic
        is_positive = bool(subj_idx % 2 == 1)
        sub_profile: Literal["normoglycemic", "prediabetic", "t2dm_early"]
        if not is_positive:
            sub_profile = "normoglycemic"
        elif rng.random() < 0.60:
            sub_profile = "prediabetic"
        else:
            sub_profile = "t2dm_early"

        # Subject-level latent glycemic & clinical traits with realistic inter-subject overlap
        if sub_profile == "normoglycemic":
            baseline = float(rng.normal(97.0, 12.0))
            meal_amp = float(rng.normal(38.0, 15.0))
            noise_sd = float(rng.uniform(5.0, 10.0))
            dawn_amp = float(rng.normal(8.0, 4.5))
            age = int(np.clip(rng.normal(43, 12), 21, 78))
            bmi = float(np.clip(rng.normal(25.0, 3.8), 17.5, 40.0))
            hba1c = float(np.clip(rng.normal(5.35, 0.38), 4.3, 6.2))
            sbp = float(np.clip(rng.normal(120, 13), 92, 168))
            dbp = float(np.clip(rng.normal(76, 8), 55, 102))
            fam_hx = 1 if rng.random() < 0.24 else 0
            htn_hx = 1 if rng.random() < 0.18 else 0
            gdm_hx = 1 if rng.random() < 0.04 else 0
            fpg = float(np.clip(rng.normal(93, 11), 68, 122))
        elif sub_profile == "prediabetic":
            baseline = float(rng.normal(109.0, 12.5))
            meal_amp = float(rng.normal(53.0, 16.0))
            noise_sd = float(rng.uniform(6.5, 11.5))
            dawn_amp = float(rng.normal(12.0, 5.5))
            age = int(np.clip(rng.normal(50, 11), 25, 82))
            bmi = float(np.clip(rng.normal(27.6, 4.1), 19.0, 44.0))
            hba1c = float(np.clip(rng.normal(5.85, 0.35), 5.1, 6.6))
            sbp = float(np.clip(rng.normal(128, 14), 98, 178))
            dbp = float(np.clip(rng.normal(80, 9), 60, 110))
            fam_hx = 1 if rng.random() < 0.45 else 0
            htn_hx = 1 if rng.random() < 0.35 else 0
            gdm_hx = 1 if rng.random() < 0.10 else 0
            fpg = float(np.clip(rng.normal(107, 12), 82, 134))
        else:
            baseline = float(rng.normal(128.0, 16.5))
            meal_amp = float(rng.normal(72.0, 19.0))
            noise_sd = float(rng.uniform(8.0, 14.0))
            dawn_amp = float(rng.normal(17.0, 6.0))
            age = int(np.clip(rng.normal(56, 10), 28, 85))
            bmi = float(np.clip(rng.normal(29.8, 4.4), 20.0, 46.0))
            hba1c = float(np.clip(rng.normal(6.85, 0.65), 5.8, 9.8))
            sbp = float(np.clip(rng.normal(135, 15), 102, 185))
            dbp = float(np.clip(rng.normal(84, 9), 60, 112))
            fam_hx = 1 if rng.random() < 0.60 else 0
            htn_hx = 1 if rng.random() < 0.48 else 0
            gdm_hx = 1 if rng.random() < 0.15 else 0
            fpg = float(np.clip(rng.normal(128, 20), 92, 210))

        # Simulate realistic partial missingness in clinical metadata (~20-30%)
        clinical_inputs = {
            "age": age,
            "bmi": round(bmi, 1) if rng.random() > 0.12 else None,
            "hba1c_percent": round(hba1c, 2) if rng.random() > 0.28 else None,
            "systolic_bp": round(sbp, 0) if rng.random() > 0.18 else None,
            "diastolic_bp": round(dbp, 0) if rng.random() > 0.18 else None,
            "family_history_diabetes": fam_hx if rng.random() > 0.25 else None,
            "hypertension_history": htn_hx if rng.random() > 0.25 else None,
            "gestational_diabetes_history": gdm_hx if rng.random() > 0.35 else None,
            "fasting_glucose_mg_dl": round(fpg, 1) if rng.random() > 0.30 else None,
        }

        # Mix of full 8-day wear (~70%) and shorter 3-day wear (~30%) so 7d coverage varies realistically
        subj_days = days_per_subject if (days_per_subject <= 3 or rng.random() < 0.72) else 3
        total_steps = subj_days * 24 * 4  # 15-min cadence
        cgm_readings: list[dict[str, Any]] = []
        for step in range(total_steps):
            if rng.random() < 0.04:  # 4% missing sensor dropouts
                continue
            ts = base_start + timedelta(minutes=step * 15)
            hod = ts.hour + ts.minute / 60.0
            dawn = dawn_amp * np.exp(-0.5 * ((hod - 5.5) / 1.8) ** 2)
            meal = 0.0
            for mh in (8.0, 13.0, 19.5):
                dh = (hod - mh) % 24.0
                if 0.0 <= dh <= 4.5:
                    peak = 1.1 if sub_profile == "normoglycemic" else 1.45
                    width = 0.75 if sub_profile == "normoglycemic" else 1.1
                    meal += meal_amp * np.exp(-0.5 * ((dh - peak) / width) ** 2)
            glu = float(np.clip(baseline + dawn + meal + rng.normal(0.0, noise_sd), 45.0, 400.0))
            cgm_readings.append({"recorded_at": ts, "glucose_mg_dl": round(glu, 2)})

        windows = extractor.extract_non_overlapping_windows(
            readings=cgm_readings,
            clinical_inputs=clinical_inputs,
            window_hours=24,
            min_readings_per_window=24,
        )
        patient_code = f"BENCH_{subj_idx:04d}"
        for win in windows:
            rows.append({col: win.features.get(col) for col in ALL_MODEL_FEATURE_NAMES})
            labels.append(1 if is_positive else 0)
            groups.append(patient_code)

    X_df = pd.DataFrame(rows, columns=ALL_MODEL_FEATURE_NAMES, dtype=float)
    y_arr = np.asarray(labels, dtype=int)
    groups_arr = np.asarray(groups, dtype=str)

    return PreparedTrainingDataset(
        X=X_df,
        y=y_arr,
        groups=groups_arr,
        feature_names=list(ALL_MODEL_FEATURE_NAMES),
        dataset_name="SyntheticCrossSectionalCGMBenchmark",
        dataset_version=f"synthetic-benchmark-seed{seed}-n{n_subjects}",
        study_design="cross_sectional_synthetic_benchmark",
        prediction_scope="classification_of_existing_glycemic_status_benchmark_only",
        positive_label_definition="Synthetic benchmark dysglycemia profile (prediabetic / early T2DM)",
        negative_label_definition="Synthetic benchmark normoglycemic profile",
        n_subjects=n_subjects,
        n_windows=len(y_arr),
        positive_count=int(np.sum(y_arr == 1)),
        negative_count=int(np.sum(y_arr == 0)),
    )
