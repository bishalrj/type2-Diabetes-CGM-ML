export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  environment: string;
  database_connected: boolean;
  timestamp: string;
}

export interface CGMReadingRead {
  id: number;
  patient_id: string;
  recorded_at: string;
  glucose_mg_dl: number;
  raw_glucose_value: number | null;
  raw_unit: string;
  source_device: string;
  data_source: string;
  trend_direction: string | null;
  trend_arrow: string | null;
  is_simulated: boolean;
  is_valid: boolean;
  quality_flags: string[] | Record<string, unknown> | null;
  ingestion_batch_id: string | null;
  created_at: string;
}

export interface CGMGapInterval {
  patient_id: string;
  gap_start: string;
  gap_end: string;
  duration_minutes: number;
  expected_interval_minutes: number;
}

export interface GlycemicMetricsSummary {
  reading_count: number;
  mean_mg_dl: number | null;
  std_mg_dl: number | null;
  cv_percent: number | null;
  min_mg_dl: number | null;
  max_mg_dl: number | null;
  time_in_range_70_180_pct: number | null;
  time_below_70_pct: number | null;
  time_above_180_pct: number | null;
  estimated_gmi_percent: number | null;
  j_index: number | null;
  scaled_mean_zscore_ready: boolean;
}

export interface CGMReadingsResponse {
  total: number;
  limit: number;
  offset: number;
  patient_id: string | null;
  readings: CGMReadingRead[];
}

export interface CGMLatestResponse {
  patient_id: string | null;
  count: number;
  readings: CGMReadingRead[];
}

export interface CGMHistoryResponse {
  patient_id: string;
  total_readings: number;
  start_time: string | null;
  end_time: string | null;
  missing_intervals: CGMGapInterval[];
  metrics: GlycemicMetricsSummary;
  readings: CGMReadingRead[];
}

export interface CGMPreprocessingReport {
  total_raw_records: number;
  total_valid_records: number;
  total_missing_values_dropped: number;
  total_invalid_timestamps_dropped: number;
  total_invalid_glucose_dropped: number;
  total_duplicates_removed: number;
  total_irregular_intervals_flagged: number;
  total_missing_intervals_detected: number;
  patients_processed: string[];
  warnings: string[];
}

export interface CGMUploadResponse {
  status: string;
  batch_id: string;
  filename: string;
  records_persisted: number;
  records_skipped_existing: number;
  preprocessing_report: CGMPreprocessingReport;
}

export interface CGMSyncRequest {
  mode: "nightscout" | "simulated";
  patient_id: string;
  count: number;
  profile?: "normoglycemic" | "prediabetic" | "t2dm_early";
  source_device?: string;
  seed?: number;
}

export interface CGMSyncResponse {
  status: string;
  mode: string;
  patient_id: string;
  batch_id: string;
  is_simulated: boolean;
  note: string;
  records_fetched: number;
  records_persisted: number;
  records_skipped_existing: number;
  preprocessing_report: CGMPreprocessingReport;
}

export interface CGMStatusResponse {
  service_status: string;
  database_connected: boolean;
  total_patients: number;
  total_cgm_readings: number;
  real_cgm_readings: number;
  simulated_cgm_readings: number;
  latest_reading_at: string | null;
  nightscout_configured: boolean;
  nightscout_reachable: boolean | null;
  nightscout_status_message: string;
  sources_breakdown: Record<string, number>;
}

export interface PatientRead {
  id: number;
  external_patient_id: string;
  source_dataset: string | null;
  is_synthetic: boolean;
  age: number | null;
  sex: string | null;
  confirmed_diagnosis: string | null;
  original_label_definition: string | null;
  label_confirmed: boolean;
  created_at: string;
  updated_at: string;
}

export interface ClinicalMeasurementRead {
  id: number;
  measured_at: string | null;
  dataset_name: string | null;
  bmi: number | null;
  hba1c_percent: number | null;
  fasting_glucose_mg_dl: number | null;
  postprandial_2h_glucose_mg_dl: number | null;
  fasting_insulin_uiu_ml: number | null;
  homa_ir: number | null;
  systolic_bp: number | null;
  diastolic_bp: number | null;
  diabetes_duration_years: number | null;
  confirmed_label: string | null;
  original_label_value: string | null;
  original_label_definition: string | null;
  is_confirmed_diagnosis: boolean;
  extra_measurements: Record<string, unknown> | null;
}

export interface PatientDetailResponse extends PatientRead {
  cgm_reading_count: number;
  clinical_measurements: ClinicalMeasurementRead[];
}

export interface ClinicalFeaturesInput {
  age?: number | null;
  bmi?: number | null;
  hba1c_percent?: number | null;
  systolic_bp?: number | null;
  diastolic_bp?: number | null;
  family_history_diabetes?: boolean | null;
  hypertension_history?: boolean | null;
  gestational_diabetes_history?: boolean | null;
  fasting_glucose_mg_dl?: number | null;
}

export interface PredictionRequest {
  patient_id?: string;
  clinical_features?: ClinicalFeaturesInput;
  model_version?: string;
  model_key?: "logistic_regression" | "random_forest" | "xgboost";
  persist_result?: boolean;
}

export interface WindowCoverageSchema {
  window_label: string;
  window_hours: number;
  actual_readings: number;
  expected_readings: number;
  inferred_interval_minutes: number;
  coverage_pct: number;
  missing_data_pct: number;
  span_hours: number;
  gap_count: number;
  meets_min_coverage: boolean;
  has_morning_data: boolean;
  has_nighttime_data: boolean;
  start_time: string | null;
  end_time: string | null;
}

export interface InputDataQualitySchema {
  quality_tier: "sufficient" | "partial" | "insufficient";
  is_simulated_input: boolean;
  coverage_24h: WindowCoverageSchema;
  coverage_7d: WindowCoverageSchema;
  provided_clinical_fields: string[];
  missing_clinical_fields: string[];
  warnings: string[];
}

export interface RiskThresholdsSchema {
  low_max: number;
  high_min: number;
  limitations: string;
}

export interface PredictionResponse {
  prediction_id: number | null;
  patient_id: string | null;
  predicted_risk_category: "low" | "moderate" | "high";
  predicted_class: string;
  model_probability: number;
  model_name: string;
  model_version: string;
  algorithm: string;
  prediction_scope: string;
  calibration_disclaimer: string;
  risk_thresholds: RiskThresholdsSchema;
  input_data_quality: InputDataQualitySchema;
  top_contributing_features: Array<{
    feature: string;
    relative_importance: number;
    observed_value: number | null;
  }>;
  extracted_features_snapshot: Record<string, number | null>;
  prediction_timestamp: string;
}

export interface PredictionHistoryItem {
  id: number;
  patient_id: string;
  model_name: string | null;
  model_version: string | null;
  predicted_class: string;
  risk_probability: number;
  risk_tier: "low" | "moderate" | "high" | string;
  window_start: string | null;
  window_end: string | null;
  is_simulated_input: boolean;
  feature_snapshot: Record<string, number | null> | null;
  explanation_summary: Record<string, unknown> | null;
  predicted_at: string;
}

export interface PredictionHistoryResponse {
  total: number;
  limit: number;
  offset: number;
  patient_id: string | null;
  predictions: PredictionHistoryItem[];
}

export interface PredictionLatestResponse {
  patient_id: string | null;
  count: number;
  predictions: PredictionHistoryItem[];
}

export interface ModelInfoResponse {
  model_name: string;
  model_version: string;
  algorithm: string;
  framework: string;
  is_active: boolean;
  training_dataset: string | null;
  dataset_version: string | null;
  study_design: string;
  prediction_scope: string;
  explainability_method: string | null;
  feature_count: number;
  feature_names: string[];
  hyperparameters: Record<string, unknown> | null;
  risk_thresholds: RiskThresholdsSchema;
  artifact_path: string | null;
  trained_at: string;
  research_constraints: Record<string, string>;
}

export interface ModelMetricsResponse {
  model_version: string;
  selected_model_key: string;
  selection_criterion: string;
  trained_at: string;
  dataset: Record<string, unknown>;
  models: Record<
    string,
    {
      model_key: string;
      display_name: string;
      is_selected: boolean;
      metrics: Record<string, unknown>;
      cv_summary: Record<string, unknown>;
      hyperparameters: Record<string, unknown>;
      artifact_path: string;
    }
  >;
  plots: Record<string, string>;
  research_constraints: Record<string, string>;
}

export interface ClinicalInterpretationSchema {
  summary: string;
  upward_score_associations: string[];
  downward_score_associations: string[];
  clinical_disclaimer: string;
  non_causal_notice: string;
}

export interface GlobalSHAPFeature {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
  max_abs_shap: number;
  value_contribution_correlation: number;
  learned_direction_pattern: string;
}

export interface GlobalSHAPResponse {
  model_key: string;
  model_name: string;
  model_version: string;
  algorithm: string;
  explainer_type: string;
  samples_evaluated: number;
  expected_base_value: number;
  top_features: GlobalSHAPFeature[];
  all_features_count: number;
  plots: Record<string, string>;
  cache_hit: boolean;
  clinical_interpretation_note: string;
}

export interface LocalSHAPContribution {
  rank: number;
  feature: string;
  base_feature: string;
  raw_value: number | null;
  imputed_value: number;
  was_missing: boolean;
  shap_value: number;
  abs_shap_value: number;
  direction: string;
}

export interface LocalSHAPResponse {
  prediction_id: number;
  patient_id: string;
  model_key: string;
  model_name: string;
  model_version: string;
  method: string;
  explainer_type: string;
  base_value: number;
  shap_output_sum: number;
  model_probability: number;
  predicted_risk_category: string;
  positive_contributions: LocalSHAPContribution[];
  negative_contributions: LocalSHAPContribution[];
  all_feature_contributions: LocalSHAPContribution[];
  plots: Record<string, string>;
  clinical_interpretation: ClinicalInterpretationSchema;
  cache_hit: boolean;
}

export interface LocalLIMEContribution {
  rank: number;
  feature: string;
  base_feature: string;
  rule: string;
  raw_value: number | null;
  imputed_value: number;
  was_missing: boolean;
  weight: number;
  abs_weight: number;
  direction: string;
}

export interface LocalLIMEResponse {
  prediction_id: number;
  patient_id: string;
  model_key: string;
  model_name: string;
  model_version: string;
  method: string;
  num_samples_used: number;
  num_features_requested: number;
  model_probability: number;
  predicted_risk_category: string;
  local_surrogate_prediction: number;
  intercept: number;
  local_fidelity_r2: number;
  confidence_note: string;
  most_influential_features: LocalLIMEContribution[];
  positive_contributions: LocalLIMEContribution[];
  negative_contributions: LocalLIMEContribution[];
  plots: Record<string, string>;
  clinical_interpretation: ClinicalInterpretationSchema;
  cache_hit: boolean;
}

export interface XAIComparisonRow {
  feature: string;
  in_shap_top_k: boolean;
  in_lime_top_k: boolean;
  shap_rank: number | null;
  shap_value: number | null;
  shap_direction: string | null;
  lime_rank: number | null;
  lime_weight: number | null;
  lime_rule: string | null;
  lime_direction: string | null;
  direction_agrees: boolean | null;
}

export interface XAIComparisonResponse {
  prediction_id: number;
  patient_id: string;
  model_key: string;
  model_name: string;
  model_version: string;
  model_probability: number;
  predicted_risk_category: string;
  top_k: number;
  shap_top_features: string[];
  lime_top_features: string[];
  shared_top_features: string[];
  overlap_count: number;
  jaccard_similarity: number;
  direction_agreement_rate: number;
  spearman_rank_correlation: number | null;
  consistency_level: "high" | "moderate" | "low" | string;
  feature_comparison: XAIComparisonRow[];
  why_shap_and_lime_differ: string[];
  shap_clinical_interpretation: ClinicalInterpretationSchema;
  lime_clinical_interpretation: ClinicalInterpretationSchema;
  plots: Record<string, string>;
}

export type SourceType = "public_dataset" | "nightscout" | "synthetic_simulation";
export type VariabilityPattern =
  | "normoglycemic"
  | "prediabetic"
  | "t2dm_early"
  | "high_variability";

export interface UnifiedCGMRecord {
  patient_id: string;
  timestamp: string;
  glucose_value: number;
  glucose_unit: string;
  source_type: SourceType;
  dataset_id: string;
  is_synthetic: boolean;
  original_timestamp: string | null;
  source_device: string | null;
  trend_direction: string | null;
  trend_arrow: string | null;
  provenance: Record<string, unknown> | null;
}

export interface UnifiedReadingsResponse {
  total: number;
  source_type: SourceType | null;
  dataset_id: string | null;
  patient_id: string | null;
  readings: UnifiedCGMRecord[];
}

export interface SimulationConfigureRequest {
  patient_id: string;
  interval_minutes: number;
  variability_pattern: VariabilityPattern;
  speed_multiplier: number;
  missing_rate: number;
  noise_sd?: number | null;
  seed_history_count?: number;
  seed?: number | null;
}

export interface SimulationStatusResponse {
  is_running: boolean;
  patient_id: string;
  dataset_id: string;
  source_type: "synthetic_simulation";
  is_synthetic: true;
  variability_pattern: VariabilityPattern;
  interval_minutes: number;
  speed_multiplier: number;
  tick_interval_seconds: number;
  missing_rate: number;
  noise_sd: number | null;
  readings_generated: number;
  readings_dropped_simulated_gap: number;
  started_at: string | null;
  last_reading_at: string | null;
  latest_glucose_mg_dl: number | null;
  notice: string;
}

export interface SimulationReadingsResponse {
  patient_id: string;
  dataset_id: string;
  is_synthetic: true;
  count: number;
  readings: UnifiedCGMRecord[];
}
