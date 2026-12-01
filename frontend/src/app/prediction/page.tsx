"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  BrainCircuit,
  FileText,
  Loader2,
  Stethoscope,
} from "lucide-react";
import {
  extractApiError,
  fetchCgmHistory,
  fetchModelInfo,
  fetchPatientDetail,
  fetchPatients,
  predictDiabetesRisk,
} from "@/lib/api";
import type {
  CGMHistoryResponse,
  ModelInfoResponse,
  PatientRead,
  PredictionResponse,
} from "@/types/api";
import {
  DataSourceBadge,
  ErrorAlert,
  ResearchDisclaimerBanner,
  RiskBadge,
} from "@/components/ui/StateCards";

export default function PredictionPage() {
  const [patients, setPatients] = useState<PatientRead[]>([]);
  const [selectedPatient, setSelectedPatient] = useState<string>("");
  const [cgmPreview, setCgmPreview] = useState<CGMHistoryResponse | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [modelKey, setModelKey] = useState<"" | "random_forest" | "xgboost" | "logistic_regression">("");

  // Optional clinical inputs (empty string = omitted, never fabricated)
  const [age, setAge] = useState("");
  const [bmi, setBmi] = useState("");
  const [hba1c, setHba1c] = useState("");
  const [sbp, setSbp] = useState("");
  const [dbp, setDbp] = useState("");
  const [fpg, setFpg] = useState("");
  const [familyHx, setFamilyHx] = useState<"" | "true" | "false">("");
  const [htnHx, setHtnHx] = useState<"" | "true" | "false">("");
  const [gdmHx, setGdmHx] = useState<"" | "true" | "false">("");

  const [loadingInit, setLoadingInit] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  useEffect(() => {
    Promise.all([fetchPatients(100), fetchModelInfo().catch(() => null)])
      .then(([pList, mInfo]) => {
        setPatients(pList);
        setModelInfo(mInfo);
        if (pList.length > 0) {
          setSelectedPatient(pList[0].external_patient_id);
        }
      })
      .catch((err) => setError(extractApiError(err)))
      .finally(() => setLoadingInit(false));
  }, []);

  // Automatically fetch available CGM features and stored clinical values for selected patient
  useEffect(() => {
    if (!selectedPatient) {
      setCgmPreview(null);
      return;
    }
    let active = true;
    Promise.all([
      fetchCgmHistory(selectedPatient, { limit: 500 }).catch(() => null),
      fetchPatientDetail(selectedPatient).catch(() => null),
    ]).then(([hist, detail]) => {
      if (!active) return;
      setCgmPreview(hist);
      if (detail) {
        const cm = detail.clinical_measurements[0];
        setAge(detail.age !== null ? String(detail.age) : "");
        setBmi(cm?.bmi !== null && cm?.bmi !== undefined ? String(cm.bmi) : "");
        setHba1c(
          cm?.hba1c_percent !== null && cm?.hba1c_percent !== undefined
            ? String(cm.hba1c_percent)
            : ""
        );
        setSbp(cm?.systolic_bp !== null && cm?.systolic_bp !== undefined ? String(cm.systolic_bp) : "");
        setDbp(cm?.diastolic_bp !== null && cm?.diastolic_bp !== undefined ? String(cm.diastolic_bp) : "");
        setFpg(
          cm?.fasting_glucose_mg_dl !== null && cm?.fasting_glucose_mg_dl !== undefined
            ? String(cm.fasting_glucose_mg_dl)
            : ""
        );
      }
    });
    return () => {
      active = false;
    };
  }, [selectedPatient]);

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedPatient) {
      setError("Please select or ingest a patient with CGM readings first.");
      return;
    }
    setPredicting(true);
    setError(null);
    try {
      const clinicalPayload = {
        age: age.trim() ? Number(age) : null,
        bmi: bmi.trim() ? Number(bmi) : null,
        hba1c_percent: hba1c.trim() ? Number(hba1c) : null,
        systolic_bp: sbp.trim() ? Number(sbp) : null,
        diastolic_bp: dbp.trim() ? Number(dbp) : null,
        fasting_glucose_mg_dl: fpg.trim() ? Number(fpg) : null,
        family_history_diabetes:
          familyHx === "" ? null : familyHx === "true",
        hypertension_history: htnHx === "" ? null : htnHx === "true",
        gestational_diabetes_history: gdmHx === "" ? null : gdmHx === "true",
      };

      const res = await predictDiabetesRisk({
        patient_id: selectedPatient,
        clinical_features: clinicalPayload,
        model_key: modelKey || undefined,
        persist_result: true,
      });
      setResult(res);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setPredicting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Diabetes Risk Prediction</h2>
        <p className="text-sm text-slate-500">
          Combine chronological CGM features with optional clinical measurements for exploratory screening.
        </p>
      </div>

      <ResearchDisclaimerBanner />

      {error && <ErrorAlert message={error} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Input Form */}
        <form
          onSubmit={handlePredict}
          className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs space-y-5 lg:col-span-6"
        >
          <div className="flex items-center justify-between border-b border-slate-100 pb-3">
            <h3 className="text-base font-semibold text-slate-900">
              Patient CGM &amp; Clinical Inputs
            </h3>
            {modelInfo && (
              <span className="text-xs font-medium text-slate-500">
                Active: {modelInfo.algorithm} ({modelInfo.model_version})
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Patient Identifier
              </label>
              <select
                value={selectedPatient}
                onChange={(e) => setSelectedPatient(e.target.value)}
                disabled={loadingInit}
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                {patients.length === 0 && <option value="">No patients available</option>}
                {patients.map((p) => (
                  <option key={p.external_patient_id} value={p.external_patient_id}>
                    {p.external_patient_id} {p.is_synthetic ? "(Simulated)" : ""}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Model Selection
              </label>
              <select
                value={modelKey}
                onChange={(e) =>
                  setModelKey(
                    e.target.value as "" | "random_forest" | "xgboost" | "logistic_regression"
                  )
                }
                className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900"
              >
                <option value="">Active Selected Model</option>
                <option value="random_forest">Random Forest</option>
                <option value="xgboost">XGBoost</option>
                <option value="logistic_regression">Logistic Regression</option>
              </select>
            </div>
          </div>

          {/* Auto-fetched CGM Summary Strip */}
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs">
            <div className="flex items-center justify-between mb-1.5">
              <span className="font-semibold text-slate-800 inline-flex items-center gap-1.5">
                <Activity className="h-3.5 w-3.5 text-blue-600" />
                Auto-Fetched CGM Telemetry
              </span>
              {cgmPreview && (
                <span className="text-slate-600">{cgmPreview.total_readings} readings</span>
              )}
            </div>
            {cgmPreview && cgmPreview.total_readings > 0 ? (
              <p className="text-slate-600">
                Mean: <span className="font-semibold">{cgmPreview.metrics.mean_mg_dl} mg/dL</span> ·
                CV: <span className="font-semibold">{cgmPreview.metrics.cv_percent}%</span> ·
                TIR: <span className="font-semibold">{cgmPreview.metrics.time_in_range_70_180_pct}%</span> ·
                Gaps: <span className="font-semibold">{cgmPreview.missing_intervals.length}</span>
              </p>
            ) : (
              <p className="text-slate-500">
                No CGM readings found for selected patient. Upload or sync CGM data first.
              </p>
            )}
          </div>

          <div>
            <p className="text-xs font-medium text-slate-700 mb-2">
              Optional Clinical Measurements (leave blank if unavailable — missing values are never fabricated)
            </p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Age (yrs)</label>
                <input
                  type="number"
                  min={0}
                  max={125}
                  value={age}
                  onChange={(e) => setAge(e.target.value)}
                  placeholder="Optional"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">BMI (kg/m²)</label>
                <input
                  type="number"
                  step="0.1"
                  value={bmi}
                  onChange={(e) => setBmi(e.target.value)}
                  placeholder="Optional"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">HbA1c (%)</label>
                <input
                  type="number"
                  step="0.1"
                  value={hba1c}
                  onChange={(e) => setHba1c(e.target.value)}
                  placeholder="Optional"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Systolic BP</label>
                <input
                  type="number"
                  value={sbp}
                  onChange={(e) => setSbp(e.target.value)}
                  placeholder="mmHg"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Diastolic BP</label>
                <input
                  type="number"
                  value={dbp}
                  onChange={(e) => setDbp(e.target.value)}
                  placeholder="mmHg"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Fasting Glucose</label>
                <input
                  type="number"
                  step="0.1"
                  value={fpg}
                  onChange={(e) => setFpg(e.target.value)}
                  placeholder="mg/dL"
                  className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-sm"
                />
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Family History</label>
                <select
                  value={familyHx}
                  onChange={(e) => setFamilyHx(e.target.value as "" | "true" | "false")}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="">Not Provided</option>
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Hypertension Hx</label>
                <select
                  value={htnHx}
                  onChange={(e) => setHtnHx(e.target.value as "" | "true" | "false")}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="">Not Provided</option>
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] text-slate-500 mb-1">Gestational DM Hx</label>
                <select
                  value={gdmHx}
                  onChange={(e) => setGdmHx(e.target.value as "" | "true" | "false")}
                  className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value="">Not Provided</option>
                  <option value="true">Yes</option>
                  <option value="false">No</option>
                </select>
              </div>
            </div>
          </div>

          <button
            type="submit"
            disabled={predicting || !selectedPatient}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
          >
            {predicting ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" /> Running Inference...
              </>
            ) : (
              <>
                <Stethoscope className="h-4 w-4" /> Predict Risk
              </>
            )}
          </button>
        </form>

        {/* Prediction Output Panel */}
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs lg:col-span-6 flex flex-col justify-between">
          {!result ? (
            <div className="flex flex-1 flex-col items-center justify-center py-12 text-center">
              <Stethoscope className="h-9 w-9 text-slate-300" />
              <h3 className="mt-3 text-sm font-semibold text-slate-800">
                Ready for Risk Screening
              </h3>
              <p className="mt-1 max-w-sm text-xs text-slate-500">
                Select a patient with ingested CGM data, add any known clinical measurements, and
                click <strong>Predict Risk</strong> to generate a traceable model score.
              </p>
            </div>
          ) : (
            <div className="space-y-5">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
                <div>
                  <p className="text-xs font-medium uppercase tracking-wider text-slate-500">
                    Model Output ({result.predicted_class})
                  </p>
                  <div className="mt-2 flex items-center gap-3">
                    <span className="text-3xl font-bold text-slate-900">
                      {(result.model_probability * 100).toFixed(1)}%
                    </span>
                    <RiskBadge tier={result.predicted_risk_category} />
                  </div>
                </div>
                <DataSourceBadge isSimulated={result.input_data_quality.is_simulated_input} />
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs">
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-slate-500">Model Name &amp; Version</p>
                  <p className="mt-0.5 font-semibold text-slate-900">
                    {result.model_name} ({result.model_version})
                  </p>
                  <p className="text-[11px] text-slate-500">{result.algorithm}</p>
                </div>
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
                  <p className="text-slate-500">Data Quality &amp; Timestamp</p>
                  <p className="mt-0.5 font-semibold text-slate-900 capitalize">
                    {result.input_data_quality.quality_tier} (24h:{" "}
                    {result.input_data_quality.coverage_24h.coverage_pct}%)
                  </p>
                  <p className="text-[11px] text-slate-500">
                    {new Date(result.prediction_timestamp).toLocaleString()}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-slate-700">
                <p className="font-semibold text-slate-900">Calibration &amp; Scope Notice</p>
                <p className="mt-1">{result.calibration_disclaimer}</p>
              </div>

              {result.input_data_quality.warnings.length > 0 && (
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-600">
                  <p className="font-semibold text-slate-800 mb-1">Input Coverage &amp; Missingness Notes</p>
                  <ul className="list-disc pl-4 space-y-0.5">
                    {result.input_data_quality.warnings.map((w, idx) => (
                      <li key={idx}>{w}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div>
                <p className="text-xs font-semibold text-slate-800 mb-2">
                  Top Model Drivers (Run SHAP/LIME for full local attributions)
                </p>
                <div className="space-y-1.5">
                  {result.top_contributing_features.slice(0, 5).map((f) => (
                    <div
                      key={f.feature}
                      className="flex items-center justify-between rounded-md border border-slate-100 px-3 py-1.5 text-xs"
                    >
                      <span className="font-mono text-slate-700">{f.feature}</span>
                      <span className="text-slate-600">
                        val: <strong>{f.observed_value ?? "missing"}</strong> · rel:{" "}
                        {(f.relative_importance * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {result.prediction_id && (
                <div className="flex flex-wrap gap-3 pt-2 border-t border-slate-100">
                  <Link
                    href={`/xai?prediction_id=${result.prediction_id}`}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-700"
                  >
                    <BrainCircuit className="h-4 w-4" /> View SHAP &amp; LIME Explanation
                  </Link>
                  <Link
                    href={`/reports?prediction_id=${result.prediction_id}`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                  >
                    <FileText className="h-4 w-4" /> Export PDF Report
                  </Link>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
