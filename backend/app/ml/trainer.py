"""Reproducible ML training, CV tuning, serialization, and ModelMetadata registration."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from app.config import get_settings
from app.database import SessionLocal, init_db
from app.ml.dataset_builder import (
    PreparedTrainingDataset,
    build_training_dataset_from_db,
    generate_synthetic_benchmark_dataset,
)
from app.ml.evaluator import ModelEvaluationResult, evaluate_classifier
from app.ml.visualizer import generate_evaluation_plots
from app.models.model_metadata import ModelMetadata

logger = logging.getLogger(__name__)


def _build_candidate_specs(seed: int, scale_pos_weight: float) -> list[dict[str, Any]]:
    """Define the three required model families, preprocessing pipelines, and tuning grids."""
    return [
        {
            "model_key": "logistic_regression",
            "model_name": "t2d_cgm_logistic_regression",
            "display_name": "Logistic Regression",
            "algorithm": "LogisticRegression",
            "pipeline": Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median", add_indicator=True, keep_empty_features=True
                        ),
                    ),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)),
                ]
            ),
            "param_grid": {
                "clf__C": [0.05, 0.25, 1.0, 5.0],
            },
        },
        {
            "model_key": "random_forest",
            "model_name": "t2d_cgm_random_forest",
            "display_name": "Random Forest",
            "algorithm": "RandomForestClassifier",
            "pipeline": Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median", add_indicator=True, keep_empty_features=True
                        ),
                    ),
                    ("clf", RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=-1)),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [120, 240],
                "clf__max_depth": [4, 7, None],
                "clf__min_samples_leaf": [2, 5],
            },
        },
        {
            "model_key": "xgboost",
            "model_name": "t2d_cgm_xgboost",
            "display_name": "XGBoost",
            "algorithm": "XGBClassifier",
            "pipeline": Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median", add_indicator=True, keep_empty_features=True
                        ),
                    ),
                    (
                        "clf",
                        XGBClassifier(
                            objective="binary:logistic",
                            eval_metric="logloss",
                            scale_pos_weight=scale_pos_weight,
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
                "clf__subsample": [0.85, 1.0],
            },
        },
    ]


def _patient_wise_train_test_split(
    X: Any,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split dataset into train (75%) and held-out test (25%) indices with strict patient/subject
    isolation AND subject-level class stratification so neither split suffers class skew or leakage.
    """
    unique_subjects, inverse_idx = np.unique(groups, return_inverse=True)
    if len(unique_subjects) < 4:
        raise ValueError("Need at least 4 distinct subjects for patient-wise train/test splitting.")

    subject_labels = np.array(
        [int(np.round(np.mean(y[inverse_idx == i]))) for i in range(len(unique_subjects))],
        dtype=int,
    )
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train_subj_idx, test_subj_idx = next(splitter.split(unique_subjects, subject_labels))
    test_subjects = set(unique_subjects[test_subj_idx])

    is_test = np.array([g in test_subjects for g in groups], dtype=bool)
    train_idx = np.where(~is_test)[0]
    test_idx = np.where(is_test)[0]
    return train_idx, test_idx


def train_and_evaluate_models(
    dataset: PreparedTrainingDataset,
    model_version: str = "v1.0.0",
    seed: Optional[int] = None,
    model_artifacts_root: Optional[Path] = None,
    eval_artifacts_root: Optional[Path] = None,
    db: Optional[Session] = None,
) -> dict[str, Any]:
    """
    Execute subject-wise train/test split, grouped cross-validation hyperparameter tuning,
    test-set evaluation, artifact serialization via joblib, plot generation, and DB registration.
    """
    settings = get_settings()
    active_seed = seed if seed is not None else settings.ml_random_seed
    model_dir = (model_artifacts_root or Path(settings.model_artifacts_dir)) / model_version
    eval_dir = (eval_artifacts_root or Path(settings.evaluation_artifacts_dir)) / model_version
    model_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_idx, test_idx = _patient_wise_train_test_split(
        dataset.X, dataset.y, dataset.groups, active_seed
    )
    X_train, y_train, groups_train = (
        dataset.X.iloc[train_idx],
        dataset.y[train_idx],
        dataset.groups[train_idx],
    )
    X_test, y_test, groups_test = (
        dataset.X.iloc[test_idx],
        dataset.y[test_idx],
        dataset.groups[test_idx],
    )

    # Assert zero subject leakage between train and test
    assert set(groups_train).isdisjoint(set(groups_test)), "Subject leakage detected between train and test!"

    pos_train = max(1, int(np.sum(y_train == 1)))
    neg_train = max(1, int(np.sum(y_train == 0)))
    scale_pos_weight = float(neg_train / pos_train)

    unique_train_groups, inv_train = np.unique(groups_train, return_inverse=True)
    n_train_groups = len(unique_train_groups)
    subj_train_labels = np.array(
        [int(np.round(np.mean(y_train[inv_train == i]))) for i in range(n_train_groups)],
        dtype=int,
    )
    min_class_train_subjects = max(
        2, min(int(np.sum(subj_train_labels == 1)), int(np.sum(subj_train_labels == 0)))
    )
    cv_splits = min(5, max(2, min_class_train_subjects))
    if n_train_groups == len(groups_train):
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=active_seed)
        cv_groups = None
    else:
        cv = StratifiedGroupKFold(n_splits=cv_splits, shuffle=True, random_state=active_seed)
        cv_groups = groups_train

    specs = _build_candidate_specs(active_seed, scale_pos_weight)
    eval_results: list[ModelEvaluationResult] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    cv_summaries: dict[str, dict[str, Any]] = {}
    best_hyperparams: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, str] = {}

    for spec in specs:
        key = spec["model_key"]
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=cv_groups)
        best_pipeline: Pipeline = search.best_estimator_
        fitted_pipelines[key] = best_pipeline
        best_hyperparams[key] = search.best_params_
        cv_summaries[key] = {
            "cv_splits": cv_splits,
            "best_cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": search.best_params_,
        }

        y_prob = best_pipeline.predict_proba(X_test)[:, 1]
        eval_res = evaluate_classifier(
            model_key=key,
            model_display_name=spec["display_name"],
            y_true=y_test,
            y_prob=y_prob,
            threshold=0.50,
        )
        eval_results.append(eval_res)

        artifact_file = model_dir / f"{spec['model_name']}.joblib"
        joblib.dump(
            {
                "pipeline": best_pipeline,
                "feature_names": dataset.feature_names,
                "model_key": key,
                "model_name": spec["model_name"],
                "model_version": model_version,
                "algorithm": spec["algorithm"],
                "random_seed": active_seed,
                "dataset_name": dataset.dataset_name,
                "dataset_version": dataset.dataset_version,
                "study_design": dataset.study_design,
                "prediction_scope": dataset.prediction_scope,
            },
            artifact_file,
        )
        artifact_paths[key] = str(artifact_file)

    # Clinically oriented model selection (not raw accuracy alone)
    winner = max(eval_results, key=lambda r: r.clinical_composite_score)

    plot_paths = generate_evaluation_plots(
        results=eval_results,
        pipelines=fitted_pipelines,
        feature_names=dataset.feature_names,
        positive_prevalence=float(np.mean(y_test)),
        output_dir=eval_dir,
    )

    # Save deterministic training/test reference samples for SHAP & LIME explainability
    rng = np.random.default_rng(active_seed)
    max_bg = min(len(X_train), 250)
    bg_indices = np.sort(rng.choice(len(X_train), size=max_bg, replace=False))
    background_file = model_dir / "background_data.joblib"
    joblib.dump(
        {
            "X_train_sample": X_train.iloc[bg_indices].reset_index(drop=True),
            "y_train_sample": y_train[bg_indices],
            "X_test": X_test.reset_index(drop=True),
            "y_test": y_test,
            "feature_names": dataset.feature_names,
        },
        background_file,
    )

    trained_at = datetime.now(timezone.utc)
    manifest = {
        "model_version": model_version,
        "trained_at": trained_at.isoformat(),
        "random_seed": active_seed,
        "selected_model_key": winner.model_key,
        "background_data_path": str(background_file),
        "selection_criterion": (
            "Clinical composite score: 0.30*ROC_AUC + 0.25*PR_AUC + 0.25*Sensitivity "
            "+ 0.15*F1 + 0.05*(1 - Brier_Score)"
        ),
        "dataset": {
            "dataset_name": dataset.dataset_name,
            "dataset_version": dataset.dataset_version,
            "study_design": dataset.study_design,
            "prediction_scope": dataset.prediction_scope,
            "positive_label_definition": dataset.positive_label_definition,
            "negative_label_definition": dataset.negative_label_definition,
            "n_subjects_total": dataset.n_subjects,
            "n_subjects_train": int(len(np.unique(groups_train))),
            "n_subjects_test": int(len(np.unique(groups_test))),
            "n_windows_total": dataset.n_windows,
            "n_windows_train": int(len(y_train)),
            "n_windows_test": int(len(y_test)),
            "positive_rate_test": round(float(np.mean(y_test)), 4),
        },
        "feature_names": dataset.feature_names,
        "models": {
            res.model_key: {
                "display_name": res.model_display_name,
                "metrics": res.to_metrics_dict(),
                "cv_summary": cv_summaries[res.model_key],
                "hyperparameters": best_hyperparams[res.model_key],
                "artifact_path": artifact_paths[res.model_key],
                "is_selected": res.model_key == winner.model_key,
            }
            for res in eval_results
        },
        "plots": plot_paths,
        "research_constraints": {
            "cgm_diagnosis_notice": (
                "A CGM stream alone does not establish a Type-2 Diabetes diagnosis; "
                "clinical confirmation (HbA1c, fasting plasma glucose, OGTT) is required."
            ),
            "study_design_notice": (
                "Models trained on cross-sectional cohorts classify existing glycemic/diagnostic "
                "status rather than prospectively predicting future diabetes incidence."
            ),
        },
    }

    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Persist into ModelMetadata table when database session is available
    if db is not None:
        _register_models_in_db(
            db=db,
            specs=specs,
            eval_results=eval_results,
            winner_key=winner.model_key,
            model_version=model_version,
            dataset=dataset,
            cv_summaries=cv_summaries,
            best_hyperparams=best_hyperparams,
            artifact_paths=artifact_paths,
            plot_paths=plot_paths,
            trained_at=trained_at,
        )

    return manifest


def _register_models_in_db(
    db: Session,
    specs: list[dict[str, Any]],
    eval_results: list[ModelEvaluationResult],
    winner_key: str,
    model_version: str,
    dataset: PreparedTrainingDataset,
    cv_summaries: dict[str, dict[str, Any]],
    best_hyperparams: dict[str, dict[str, Any]],
    artifact_paths: dict[str, str],
    plot_paths: dict[str, str],
    trained_at: datetime,
) -> None:
    """Deactivate older models and register newly trained versions in ModelMetadata."""
    db.query(ModelMetadata).update({ModelMetadata.is_active: False})

    eval_map = {r.model_key: r for r in eval_results}
    for spec in specs:
        key = spec["model_key"]
        res = eval_map[key]
        is_winner = key == winner_key

        existing = (
            db.query(ModelMetadata)
            .filter(
                ModelMetadata.model_name == spec["model_name"],
                ModelMetadata.model_version == model_version,
            )
            .one_or_none()
        )
        metrics_payload = {
            **res.to_metrics_dict(),
            "cv": cv_summaries[key],
            "dataset_version": dataset.dataset_version,
            "study_design": dataset.study_design,
            "prediction_scope": dataset.prediction_scope,
            "plots": plot_paths,
        }

        if existing is None:
            record = ModelMetadata(
                model_name=spec["model_name"],
                model_version=model_version,
                algorithm=spec["algorithm"],
                framework="scikit-learn / xgboost",
                feature_names=dataset.feature_names,
                hyperparameters=best_hyperparams[key],
                metrics=metrics_payload,
                training_dataset=f"{dataset.dataset_name} ({dataset.dataset_version})",
                explainability_method="ModelFeatureImportance + CoefficientMagnitude",
                artifact_path=artifact_paths[key],
                is_active=is_winner,
                trained_at=trained_at,
            )
            db.add(record)
        else:
            existing.algorithm = spec["algorithm"]
            existing.feature_names = dataset.feature_names
            existing.hyperparameters = best_hyperparams[key]
            existing.metrics = metrics_payload
            existing.training_dataset = f"{dataset.dataset_name} ({dataset.dataset_version})"
            existing.artifact_path = artifact_paths[key]
            existing.is_active = is_winner
            existing.trained_at = trained_at

    db.commit()


def main() -> None:
    """CLI entrypoint for reproducible training and artifact generation."""
    parser = argparse.ArgumentParser(description="Train and evaluate T2D CGM ML models.")
    parser.add_argument(
        "--source",
        choices=["db", "demo"],
        default="demo",
        help="Training data source: 'db' (confirmed clinical cohort in DB) or 'demo' (synthetic cross-sectional benchmark).",
    )
    parser.add_argument("--version", default="v1.0.0", help="Version tag for saved artifacts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--demo-subjects",
        type=int,
        default=120,
        help="Number of synthetic benchmark subjects when --source=demo.",
    )
    parser.add_argument(
        "--skip-db",
        action="store_true",
        help="Skip registering trained model metadata into the configured database.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    db_session: Optional[Session] = None
    if not args.skip_db:
        try:
            init_db()
            db_session = SessionLocal()
        except Exception as exc:
            logger.warning("Database unavailable (%s); continuing artifact-only training.", exc)
            db_session = None

    try:
        if args.source == "db":
            if db_session is None:
                raise RuntimeError("Cannot use --source db when database connection failed.")
            dataset = build_training_dataset_from_db(db_session)
        else:
            dataset = generate_synthetic_benchmark_dataset(
                n_subjects=args.demo_subjects,
                seed=args.seed,
            )

        manifest = train_and_evaluate_models(
            dataset=dataset,
            model_version=args.version,
            seed=args.seed,
            db=db_session,
        )
        print(json.dumps(manifest, indent=2))
    finally:
        if db_session is not None:
            db_session.close()


if __name__ == "__main__":
    main()
