"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  Database,
  Droplets,
  Gauge,
  RefreshCw,
  ShieldCheck,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  extractApiError,
  fetchCgmHistory,
  fetchCgmStatus,
  fetchLatestCgm,
  fetchLatestPredictions,
  fetchPatients,
  fetchPredictionHistory,
  syncCgmData,
} from "@/lib/api";
import type {
  CGMHistoryResponse,
  CGMReadingRead,
  CGMStatusResponse,
  PatientRead,
  PredictionHistoryItem,
} from "@/types/api";
import {
  DataSourceBadge,
  EmptyState,
  ErrorAlert,
  KpiCard,
  LoadingState,
  ResearchDisclaimerBanner,
  RiskBadge,
} from "@/components/ui/StateCards";

export default function OverviewPage() {
  const [status, setStatus] = useState<CGMStatusResponse | null>(null);
  const [patients, setPatients] = useState<PatientRead[]>([]);
  const [selectedPatient, setSelectedPatient] = useState<string>("");
  const [history, setHistory] = useState<CGMHistoryResponse | null>(null);
  const [latestReading, setLatestReading] = useState<CGMReadingRead | null>(null);
  const [latestPrediction, setLatestPrediction] = useState<PredictionHistoryItem | null>(null);
  const [recentPredictions, setRecentPredictions] = useState<PredictionHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [seedingDemo, setSeedingDemo] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDashboard = useCallback(async (preferredPatient?: string) => {
    setLoading(true);
    setError(null);
    try {
      const [statusRes, patientsRes, predHistRes, latestPredsRes] = await Promise.all([
        fetchCgmStatus(false),
        fetchPatients(100),
        fetchPredictionHistory({ limit: 8 }),
        fetchLatestPredictions({ limit: 10 }),
      ]);

      setStatus(statusRes);
      setPatients(patientsRes);
      setRecentPredictions(predHistRes.predictions);

      const targetPatient =
        preferredPatient ||
        (patientsRes.length > 0 ? patientsRes[0].external_patient_id : "");
      setSelectedPatient(targetPatient);

      if (targetPatient) {
        const [histRes, latestRes] = await Promise.all([
          fetchCgmHistory(targetPatient, { limit: 288 }),
          fetchLatestCgm({ patient_id: targetPatient, limit: 1 }),
        ]);
        setHistory(histRes);
        setLatestReading(latestRes.readings[0] ?? null);
        const matchPred = latestPredsRes.predictions.find(
          (p) => p.patient_id === targetPatient
        );
        setLatestPrediction(matchPred ?? predHistRes.predictions[0] ?? null);
      } else {
        setHistory(null);
        setLatestReading(null);
        setLatestPrediction(predHistRes.predictions[0] ?? null);
      }
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDashboard();
  }, [loadDashboard]);

  const handlePatientChange = async (pid: string) => {
    setSelectedPatient(pid);
    await loadDashboard(pid);
  };

  const handleGenerateDemoCohort = async () => {
    setSeedingDemo(true);
    setError(null);
    try {
      await syncCgmData({
        mode: "simulated",
        patient_id: "demo_patient_01",
        count: 144,
        profile: "prediabetic",
        seed: 42,
      });
      await loadDashboard("demo_patient_01");
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSeedingDemo(false);
    }
  };

  const chartData =
    history?.readings.map((r) => ({
      time: new Date(r.recorded_at).toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
      fullTime: new Date(r.recorded_at).toLocaleString(),
      glucose: r.glucose_mg_dl,
    })) ?? [];

  const dataQualityLabel = history
    ? history.missing_intervals.length === 0 && history.total_readings >= 24
      ? "Good Coverage"
      : history.total_readings > 0
      ? `${history.missing_intervals.length} Gap(s)`
      : "No Data"
    : "Awaiting CGM";

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Overview Dashboard</h2>
          <p className="text-sm text-slate-500">
            Cohort glycemic telemetry, data quality summary, and recent model risk assessments.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {patients.length > 0 && (
            <select
              value={selectedPatient}
              onChange={(e) => handlePatientChange(e.target.value)}
              aria-label="Select patient"
              className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 shadow-xs focus:border-blue-500 focus:outline-none"
            >
              {patients.map((p) => (
                <option key={p.external_patient_id} value={p.external_patient_id}>
                  {p.external_patient_id} {p.is_synthetic ? "(Simulated)" : ""}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            onClick={() => loadDashboard(selectedPatient || undefined)}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            <RefreshCw className="h-4 w-4" />
            Refresh
          </button>
        </div>
      </div>

      <ResearchDisclaimerBanner compact />

      {error && <ErrorAlert message={error} onRetry={() => loadDashboard(selectedPatient || undefined)} />}

      {loading ? (
        <LoadingState />
      ) : (
        <>
          {/* KPI Grid */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
            <KpiCard
              title="Total CGM Readings"
              value={status?.total_cgm_readings ?? 0}
              subtitle={`${status?.real_cgm_readings ?? 0} real · ${status?.simulated_cgm_readings ?? 0} simulated`}
              icon={<Database className="h-5 w-5" />}
              accent="blue"
            />
            <KpiCard
              title="Latest Glucose Reading"
              value={latestReading ? `${latestReading.glucose_mg_dl} mg/dL` : "—"}
              subtitle={
                latestReading
                  ? `${latestReading.trend_arrow ?? ""} ${new Date(latestReading.recorded_at).toLocaleString()}`
                  : "No readings recorded for patient"
              }
              icon={<Droplets className="h-5 w-5" />}
              accent="teal"
            />
            <KpiCard
              title="Average Glucose"
              value={
                history?.metrics.mean_mg_dl !== null && history?.metrics.mean_mg_dl !== undefined
                  ? `${history.metrics.mean_mg_dl} mg/dL`
                  : "—"
              }
              subtitle={
                history?.metrics.estimated_gmi_percent
                  ? `Estimated GMI: ${history.metrics.estimated_gmi_percent}%`
                  : "Requires CGM history"
              }
              icon={<Activity className="h-5 w-5" />}
              accent="blue"
            />
            <KpiCard
              title="Glucose Variability (CV%)"
              value={
                history?.metrics.cv_percent !== null && history?.metrics.cv_percent !== undefined
                  ? `${history.metrics.cv_percent}%`
                  : "—"
              }
              subtitle={
                history?.metrics.std_mg_dl !== null && history?.metrics.std_mg_dl !== undefined
                  ? `SD: ${history.metrics.std_mg_dl} mg/dL (Target < 36%)`
                  : "Target clinical CV < 36%"
              }
              icon={<TrendingUp className="h-5 w-5" />}
              accent="teal"
            />
            <KpiCard
              title="Latest Model Risk Estimate"
              value={
                latestPrediction
                  ? `${(latestPrediction.risk_probability * 100).toFixed(1)}%`
                  : "—"
              }
              subtitle={
                latestPrediction
                  ? `${latestPrediction.risk_tier.toUpperCase()} (${latestPrediction.model_version ?? "active"})`
                  : "Run prediction on Risk Prediction page"
              }
              icon={<Gauge className="h-5 w-5" />}
              accent={
                latestPrediction?.risk_tier === "high"
                  ? "rose"
                  : latestPrediction?.risk_tier === "moderate"
                  ? "amber"
                  : "teal"
              }
            />
            <KpiCard
              title="Data Quality Status"
              value={dataQualityLabel}
              subtitle={
                history?.metrics.time_in_range_70_180_pct !== null &&
                history?.metrics.time_in_range_70_180_pct !== undefined
                  ? `TIR 70–180: ${history.metrics.time_in_range_70_180_pct}% · ${history.total_readings} pts`
                  : status?.nightscout_status_message ?? "Monitoring status"
              }
              icon={<ShieldCheck className="h-5 w-5" />}
              accent="slate"
            />
          </div>

          {/* Glucose Trend Chart */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Glucose Trend {selectedPatient ? `— ${selectedPatient}` : ""}
                </h3>
                <p className="text-xs text-slate-500">
                  Reference target band: 70–180 mg/dL (dashed bounds)
                </p>
              </div>
              {latestReading && (
                <DataSourceBadge
                  isSimulated={latestReading.is_simulated}
                  source={latestReading.source_device}
                />
              )}
            </div>

            {chartData.length === 0 ? (
              <EmptyState
                title="No CGM Readings Loaded"
                description="Upload a CGM CSV file on the Live Monitoring page or generate a demonstration stream to inspect glucose trends."
                action={
                  <button
                    type="button"
                    disabled={seedingDemo}
                    onClick={handleGenerateDemoCohort}
                    className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
                  >
                    {seedingDemo ? "Generating Demo Stream..." : "Generate Demo CGM Stream"}
                  </button>
                }
              />
            ) : (
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#64748B" }} minTickGap={24} />
                    <YAxis domain={[40, "auto"]} tick={{ fontSize: 11, fill: "#64748B" }} unit=" mg/dL" width={72} />
                    <Tooltip
                      formatter={(val) => [`${val} mg/dL`, "Glucose"]}
                      labelFormatter={(_label, payload) =>
                        payload?.[0]?.payload?.fullTime || _label
                      }
                    />
                    <ReferenceLine y={180} stroke="#D97706" strokeDasharray="4 4" label={{ value: "180", fill: "#D97706", fontSize: 10 }} />
                    <ReferenceLine y={70} stroke="#0D9488" strokeDasharray="4 4" label={{ value: "70", fill: "#0D9488", fontSize: 10 }} />
                    <Area
                      type="monotone"
                      dataKey="glucose"
                      stroke="#2563EB"
                      strokeWidth={2}
                      fill="#DBEAFE"
                      fillOpacity={0.5}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>

          {/* Recent Prediction History */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Recent Prediction History
                </h3>
                <p className="text-xs text-slate-500">
                  Latest stored model evaluations traceable to model versions
                </p>
              </div>
              <Link
                href="/history"
                className="inline-flex items-center gap-1 text-xs font-semibold text-blue-600 hover:text-blue-700"
              >
                View all <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>

            {recentPredictions.length === 0 ? (
              <EmptyState
                title="No Predictions Recorded Yet"
                description="Run a risk assessment from the Diabetes Risk Prediction page to log predictions and inspect SHAP/LIME explanations."
                action={
                  <Link
                    href="/prediction"
                    className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
                  >
                    Go to Risk Prediction
                  </Link>
                }
              />
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs uppercase text-slate-500">
                      <th className="py-2.5 pr-4">ID</th>
                      <th className="py-2.5 pr-4">Patient</th>
                      <th className="py-2.5 pr-4">Risk Tier</th>
                      <th className="py-2.5 pr-4">Model Score</th>
                      <th className="py-2.5 pr-4">Model Version</th>
                      <th className="py-2.5 pr-4">Timestamp</th>
                      <th className="py-2.5 text-right">Actions</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {recentPredictions.map((pred) => (
                      <tr key={pred.id} className="hover:bg-slate-50">
                        <td className="py-3 pr-4 font-mono text-xs text-slate-600">#{pred.id}</td>
                        <td className="py-3 pr-4 font-medium text-slate-900">
                          {pred.patient_id}
                          {pred.is_simulated_input && (
                            <span className="ml-2 text-[11px] text-amber-700">(Sim)</span>
                          )}
                        </td>
                        <td className="py-3 pr-4">
                          <RiskBadge tier={pred.risk_tier} />
                        </td>
                        <td className="py-3 pr-4 font-medium text-slate-800">
                          {(pred.risk_probability * 100).toFixed(1)}%
                        </td>
                        <td className="py-3 pr-4 text-xs text-slate-600">
                          {pred.model_name ?? "—"} ({pred.model_version ?? "—"})
                        </td>
                        <td className="py-3 pr-4 text-xs text-slate-500">
                          {new Date(pred.predicted_at).toLocaleString()}
                        </td>
                        <td className="py-3 text-right">
                          <Link
                            href={`/xai?prediction_id=${pred.id}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-blue-700 hover:bg-blue-50"
                          >
                            <BrainCircuit className="h-3.5 w-3.5" /> Explain
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
