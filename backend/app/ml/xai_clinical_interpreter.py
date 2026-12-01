"""Clinical interpretation layer translating SHAP/LIME feature attributions into non-causal prose."""

from __future__ import annotations

from typing import Any


FEATURE_DESCRIPTIONS: dict[str, str] = {
    "mean_glucose": "average 24h glucose concentration",
    "median_glucose": "median 24h glucose level",
    "min_glucose": "minimum observed 24h glucose level",
    "max_glucose": "peak 24h glucose level",
    "std_glucose": "overall 24h glucose standard deviation",
    "cv_glucose": "glucose variability (coefficient of variation, CV%)",
    "p10_glucose": "10th percentile glucose level",
    "p25_glucose": "25th percentile glucose level",
    "p75_glucose": "75th percentile glucose level",
    "p90_glucose": "90th percentile glucose level",
    "iqr_glucose": "glucose interquartile range",
    "morning_mean_glucose": "morning glucose average (06:00-12:00)",
    "afternoon_evening_mean_glucose": "afternoon/evening glucose average (12:00-24:00)",
    "nighttime_mean_glucose": "nighttime glucose average (00:00-06:00)",
    "overnight_glucose_std": "overnight glucose variability (00:00-06:00 SD)",
    "overnight_glucose_cv": "overnight glucose coefficient of variation (CV%)",
    "day_night_mean_diff": "daytime vs. nighttime glucose difference",
    "hourly_pattern_std": "diurnal hourly glucose pattern amplitude",
    "glucose_trend_slope_mg_dl_per_hr": "24h glucose trend slope",
    "mean_abs_roc_mg_dl_per_min": "mean absolute rate of glucose change",
    "max_abs_roc_mg_dl_per_min": "peak rate of glucose change",
    "glucose_excursions_per_day": "daily glycemic excursion frequency",
    "mage_approx": "mean amplitude of glycemic excursions (MAGE)",
    "tir_70_180_pct": "time in range (70-180 mg/dL)",
    "tight_tir_70_140_pct": "time in tight glycemic range (70-140 mg/dL)",
    "tar_above_180_pct": "time spent above 180 mg/dL (TAR)",
    "tar_level1_181_250_pct": "time spent in mild hyperglycemia (181-250 mg/dL)",
    "tar_level2_above_250_pct": "time spent above 250 mg/dL",
    "tbr_below_70_pct": "time spent below 70 mg/dL (TBR)",
    "tbr_level1_54_69_pct": "time spent in 54-69 mg/dL range",
    "tbr_level2_below_54_pct": "time spent below 54 mg/dL",
    "gmi_percent": "glucose management indicator (GMI)",
    "j_index": "J-index glycemic variability composite",
    "lbgi": "low blood glucose index (LBGI)",
    "hbgi": "high blood glucose index (HBGI)",
    "coverage_pct": "24h CGM sensor coverage",
    "missing_data_pct": "24h CGM missing-data proportion",
    "gap_count": "number of monitoring gaps in 24h window",
    "has_morning_data": "presence of morning CGM readings",
    "has_nighttime_data": "presence of overnight CGM readings",
    "w7d_available": "availability of 7-day CGM observation window",
    "w7d_coverage_pct": "7-day CGM sensor coverage",
    "w7d_mean_glucose": "7-day average glucose",
    "w7d_cv_glucose": "7-day glucose variability (CV%)",
    "w7d_tir_70_180_pct": "7-day time in range (70-180 mg/dL)",
    "w7d_tight_tir_70_140_pct": "7-day time in tight range (70-140 mg/dL)",
    "w7d_tar_above_180_pct": "7-day time above 180 mg/dL",
    "w7d_overnight_glucose_std": "7-day overnight glucose variability",
    "w7d_glucose_excursions_per_day": "7-day daily glycemic excursion frequency",
    "w7d_hbgi": "7-day high blood glucose index (HBGI)",
    "age": "recorded age",
    "bmi": "body mass index (BMI)",
    "hba1c_percent": "recorded HbA1c (%)",
    "systolic_bp": "systolic blood pressure",
    "diastolic_bp": "diastolic blood pressure",
    "family_history_diabetes": "recorded family history of diabetes",
    "hypertension_history": "recorded hypertension history",
    "gestational_diabetes_history": "recorded gestational diabetes history",
    "fasting_glucose_mg_dl": "recorded fasting plasma glucose",
    "clinical_features_present_count": "number of clinical inputs provided",
}

CLINICAL_DISCLAIMER = (
    "This explanation summarizes statistical associations learned by the machine learning model "
    "for this input record. It does not constitute a medical diagnosis, clinical assessment, "
    "or treatment recommendation."
)

NON_CAUSAL_NOTICE = (
    "Feature contributions reflect mathematical attributions within the trained predictive model "
    "and must not be interpreted as causal mechanisms."
)


def describe_feature(feature_name: str) -> str:
    """Return a readable description for a model feature or missingness indicator."""
    if feature_name.endswith(" (missing indicator)"):
        base = feature_name.replace(" (missing indicator)", "")
        base_desc = FEATURE_DESCRIPTIONS.get(base, base.replace("_", " "))
        return f"missingness indicator for {base_desc}"
    return FEATURE_DESCRIPTIONS.get(feature_name, feature_name.replace("_", " "))


def build_clinical_interpretation(
    positive_contributions: list[dict[str, Any]],
    negative_contributions: list[dict[str, Any]],
    predicted_risk_category: str,
    model_probability: float,
    method_name: str,
    max_items: int = 3,
) -> dict[str, Any]:
    """
    Translate actual observed positive and negative model contributions into plain-English
    non-causal, non-diagnostic interpretive statements.
    """
    pos_top = positive_contributions[:max_items]
    neg_top = negative_contributions[:max_items]

    pos_phrases = [
        f"{describe_feature(item['feature'])} (observed={item.get('raw_value')})"
        if item.get("raw_value") is not None
        else describe_feature(item["feature"])
        for item in pos_top
    ]
    neg_phrases = [
        f"{describe_feature(item['feature'])} (observed={item.get('raw_value')})"
        if item.get("raw_value") is not None
        else describe_feature(item["feature"])
        for item in neg_top
    ]

    sentences: list[str] = [
        f"Using {method_name}, the model assigned a '{predicted_risk_category}' exploratory risk tier "
        f"(raw model score: {model_probability:.3f})."
    ]

    if pos_phrases:
        sentences.append(
            "Features statistically associated with a higher model risk score in this record include: "
            + "; ".join(pos_phrases)
            + "."
        )
    if neg_phrases:
        sentences.append(
            "Features statistically associated with a lower model risk score in this record include: "
            + "; ".join(neg_phrases)
            + "."
        )
    if not pos_phrases and not neg_phrases:
        sentences.append("No dominant positive or negative feature shifts were detected for this record.")

    return {
        "summary": " ".join(sentences),
        "upward_score_associations": [describe_feature(i["feature"]) for i in pos_top],
        "downward_score_associations": [describe_feature(i["feature"]) for i in neg_top],
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
        "non_causal_notice": NON_CAUSAL_NOTICE,
    }
