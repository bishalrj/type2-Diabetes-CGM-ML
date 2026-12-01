"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Download, FileText, Loader2 } from "lucide-react";
import {
  extractApiError,
  fetchCgmHistory,
  fetchLocalLime,
  fetchLocalShap,
  fetchPredictionHistory,
} from "@/lib/api";
import { generatePredictionPdfReport } from "@/lib/pdfReport";
import type {
  CGMHistoryResponse,
  LocalLIMEResponse,
  LocalSHAPResponse,
  PredictionHistoryItem,
} from "@/types/api";
import {
  DataSourceBadge,
  EmptyState,
  ErrorAlert,
  LoadingState,
  ResearchDisclaimerBanner,
  RiskBadge,
} from "@/components/ui/StateCards";

function ReportsContent() {
  const searchParams = useSearchParams();
  const initialPredParam = searchParams.get("prediction_id");

  const [predictions, setPredictions] = useState<PredictionHistoryItem[]>([]);
  const [selectedPredId, setSelectedPredId] = useState<number | null>(
    initialPredParam ? Number(initialPredParam) : null
  );
  const [selectedPred, setSelectedPred] = useState<PredictionHistoryItem | null>(null);
  const [cgmHistory, setCgmHistory] = useState<CGMHistoryResponse | null>(null);
  const [shap, setShap] = useState<LocalSHAPResponse | null>(null);
  const [lime, setLime] = useState<LocalLIMEResponse | null>(null);

  const [loadingList, setLoadingList] = useState(true);
  const [loadingReport, setLoadingReport] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchPredictionHistory({ limit: 50 })
      .then((res) => {
        setPredictions(res.predictions);
        if (!selectedPredId && res.predictions.length > 0) {
          setSelectedPredId(res.predictions[0].id);
        }
      })
      .catch((err) => setError(extractApiError(err)))
      .finally(() => setLoadingList(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadReportDetails = useCallback(async (pred: PredictionHistoryItem) => {
    setLoadingReport(true);
    setError(null);
    try {
      const [histRes, shapRes, limeRes] = await Promise.all([
        fetchCgmHistory(pred.patient_id, { limit: 500 }).catch(() => null),
        fetchLocalShap(pred.id, { top_n: 10 }),
        fetchLocalLime(pred.id, { num_features: 10 }),
      ]);
      setCgmHistory(histRes);
      setShap(shapRes);
      setLime(limeRes);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoadingReport(false);
    }
  }, []);

  useEffect(() => {
    if (!selectedPredId || predictions.length === 0) return;
    const match = predictions.find((p) => p.id === selectedPredId) ?? null;
    setSelectedPred(match);
    if (match) {
      loadReportDetails(match);
    }
  }, [selectedPredId, predictions, loadReportDetails]);

  const handleDownloadPdf = () => {
    if (!selectedPred || !shap || !lime) return;
    setDownloading(true);
    try {
      generatePredictionPdfReport({
        prediction: selectedPred,
        cgmHistory,
        shap,
        lime,
      });
    } finally {
      setDownloading(false);
    }
  };

  const snap = selectedPred?.feature_snapshot ?? {};

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Downloadable PDF Reports</h2>
          <p className="text-sm text-slate-500">
            Generate structured PDF summaries combining CGM statistics, clinical inputs, prediction, SHAP, and LIME.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {predictions.length > 0 && (
            <select
              value={selectedPredId ?? ""}
              onChange={(e) => setSelectedPredId(Number(e.target.value))}
              aria-label="Select prediction for report"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800"
            >
              {predictions.map((p) => (
                <option key={p.id} value={p.id}>
                  Prediction #{p.id} · {p.patient_id} ({(p.risk_probability * 100).toFixed(1)}%)
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            disabled={!selectedPred || !shap || !lime || downloading}
            onClick={handleDownloadPdf}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
          >
            {downloading ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Download className="h-4 w-4" />
            )}
            Download PDF Report
          </button>
        </div>
      </div>

      <ResearchDisclaimerBanner />

      {error && <ErrorAlert message={error} />}

      {loadingList ? (
        <LoadingState />
      ) : predictions.length === 0 ? (
        <EmptyState
          title="No Predictions Available for Export"
          description="Generate a prediction on the Diabetes Risk Prediction page before exporting a PDF report."
        />
      ) : loadingReport || !selectedPred || !shap || !lime ? (
        <LoadingState message="Assembling CGM metrics, SHAP, and LIME report data..." />
      ) : (
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-blue-700">
                <FileText className="h-4 w-4" /> Report Preview — Prediction #{selectedPred.id}
              </div>
              <h3 className="mt-1 text-lg font-semibold text-slate-900">
                Patient: {selectedPred.patient_id}
              </h3>
              <p className="text-xs text-slate-500">
                Model: {shap.model_name} ({shap.model_version}) · Timestamp:{" "}
                {new Date(selectedPred.predicted_at).toLocaleString()}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <DataSourceBadge isSimulated={selectedPred.is_simulated_input} />
              <RiskBadge tier={selectedPred.risk_tier} />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-lg border border-slate-200 p-4 text-xs space-y-2">
              <p className="font-semibold text-slate-900">CGM Statistics</p>
              <div className="grid grid-cols-2 gap-y-1.5 text-slate-600">
                <span>Mean Glucose:</span>
                <span className="font-semibold text-slate-900">
                  {cgmHistory?.metrics.mean_mg_dl ?? snap["mean_glucose"] ?? "—"} mg/dL
                </span>
                <span>Variability (CV%):</span>
                <span className="font-semibold text-slate-900">
                  {cgmHistory?.metrics.cv_percent ?? snap["cv_glucose"] ?? "—"}%
                </span>
                <span>Time in Range (70–180):</span>
                <span className="font-semibold text-slate-900">
                  {cgmHistory?.metrics.time_in_range_70_180_pct ?? snap["tir_70_180_pct"] ?? "—"}%
                </span>
                <span>Time Above 180 mg/dL:</span>
                <span className="font-semibold text-slate-900">
                  {cgmHistory?.metrics.time_above_180_pct ?? snap["tar_above_180_pct"] ?? "—"}%
                </span>
                <span>Time Below 70 mg/dL:</span>
                <span className="font-semibold text-slate-900">
                  {cgmHistory?.metrics.time_below_70_pct ?? snap["tbr_below_70_pct"] ?? "—"}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-200 p-4 text-xs space-y-2">
              <p className="font-semibold text-slate-900">Clinical Inputs Provided</p>
              <div className="grid grid-cols-2 gap-y-1.5 text-slate-600">
                <span>Age:</span>
                <span className="font-semibold text-slate-900">{snap["age"] ?? "Not provided"}</span>
                <span>BMI:</span>
                <span className="font-semibold text-slate-900">{snap["bmi"] ?? "Not provided"}</span>
                <span>HbA1c:</span>
                <span className="font-semibold text-slate-900">
                  {snap["hba1c_percent"] !== null && snap["hba1c_percent"] !== undefined
                    ? `${snap["hba1c_percent"]}%`
                    : "Not provided"}
                </span>
                <span>Blood Pressure:</span>
                <span className="font-semibold text-slate-900">
                  {snap["systolic_bp"] && snap["diastolic_bp"]
                    ? `${snap["systolic_bp"]}/${snap["diastolic_bp"]} mmHg`
                    : "Not provided"}
                </span>
                <span>Family History:</span>
                <span className="font-semibold text-slate-900">
                  {snap["family_history_diabetes"] === 1
                    ? "Yes"
                    : snap["family_history_diabetes"] === 0
                    ? "No"
                    : "Not provided"}
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 text-xs">
            <div className="rounded-lg border border-blue-100 bg-blue-50/40 p-4 space-y-2">
              <p className="font-semibold text-slate-900">Top SHAP Drivers</p>
              <ul className="space-y-1 text-slate-700">
                {shap.all_feature_contributions.slice(0, 6).map((c) => (
                  <li key={c.feature} className="flex justify-between">
                    <span className="font-mono">{c.feature}</span>
                    <span className="font-semibold">{c.shap_value.toFixed(4)}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-lg border border-teal-100 bg-teal-50/40 p-4 space-y-2">
              <p className="font-semibold text-slate-900">
                Top LIME Rules (Fidelity R² = {lime.local_fidelity_r2.toFixed(3)})
              </p>
              <ul className="space-y-1 text-slate-700">
                {lime.most_influential_features.slice(0, 6).map((c) => (
                  <li key={c.rule} className="flex justify-between gap-2">
                    <span className="truncate font-mono">{c.rule}</span>
                    <span className="font-semibold">{c.weight.toFixed(4)}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ReportsPage() {
  return (
    <Suspense fallback={<LoadingState message="Loading reports generator..." />}>
      <ReportsContent />
    </Suspense>
  );
}
