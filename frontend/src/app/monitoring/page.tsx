"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Clock,
  CloudDownload,
  Database,
  Play,
  Radio,
  RefreshCw,
  Square,
  Upload,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useDataSource } from "@/context/DataSourceContext";
import {
  configureSimulation,
  extractApiError,
  fetchCgmHistory,
  fetchCgmStatus,
  fetchLatestCgm,
  fetchPatients,
  fetchSimulationStatus,
  fetchUnifiedReadings,
  startSimulation,
  stopSimulation,
  syncCgmData,
  uploadCgmCsv,
} from "@/lib/api";
import type {
  CGMHistoryResponse,
  CGMReadingRead,
  CGMStatusResponse,
  PatientRead,
  SimulationStatusResponse,
  SourceType,
  UnifiedCGMRecord,
  VariabilityPattern,
} from "@/types/api";
import {
  DataSourceBadge,
  EmptyState,
  ErrorAlert,
  LoadingState,
  SuccessBanner,
} from "@/components/ui/StateCards";

export default function LiveMonitoringPage() {
  const { activeSource, setActiveSource, refreshSimStatus } = useDataSource();

  const [status, setStatus] = useState<CGMStatusResponse | null>(null);
  const [patients, setPatients] = useState<PatientRead[]>([]);
  const [selectedPatient, setSelectedPatient] = useState<string>("");
  const [history, setHistory] = useState<CGMHistoryResponse | null>(null);
  const [latest, setLatest] = useState<CGMReadingRead | null>(null);
  const [unifiedSample, setUnifiedSample] = useState<UnifiedCGMRecord[]>([]);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [bannerMsg, setBannerMsg] = useState<string | null>(null);

  // Periodic polling interval in ms (0 = disabled)
  const [pollMs, setPollMs] = useState<number>(10000);
  const [lastUpdated, setLastUpdated] = useState<string>("");

  // Continuous Simulation Engine controls
  const [simStatus, setSimStatus] = useState<SimulationStatusResponse | null>(null);
  const [simPatientId, setSimPatientId] = useState("sim_stream_01");
  const [simPattern, setSimPattern] = useState<VariabilityPattern>("prediabetic");
  const [simIntervalMin, setSimIntervalMin] = useState(5);
  const [simSpeed, setSimSpeed] = useState(300);
  const [simMissingPct, setSimMissingPct] = useState(3);
  const [simActionBusy, setSimActionBusy] = useState(false);

  // CSV upload controls
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadPatientId, setUploadPatientId] = useState("");
  const [uploadSimulated, setUploadSimulated] = useState(false);
  const [uploading, setUploading] = useState(false);

  const loadMonitoringData = useCallback(
    async (patientOverride?: string, pingNightscout = false) => {
      setError(null);
      try {
        const [statusRes, patientsRes, simRes] = await Promise.all([
          fetchCgmStatus(pingNightscout),
          fetchPatients(100),
          fetchSimulationStatus().catch(() => null),
        ]);
        setStatus(statusRes);
        setPatients(patientsRes);
        if (simRes) setSimStatus(simRes);

        const target =
          patientOverride ??
          (selectedPatient ||
            (patientsRes.length > 0 ? patientsRes[0].external_patient_id : ""));
        setSelectedPatient(target);

        if (target) {
          const [histRes, latestRes, unifiedRes] = await Promise.all([
            fetchCgmHistory(target, { limit: 500 }),
            fetchLatestCgm({ patient_id: target, limit: 1 }),
            fetchUnifiedReadings({ patient_id: target, limit: 25 }),
          ]);
          setHistory(histRes);
          setLatest(latestRes.readings[0] ?? null);
          setUnifiedSample(unifiedRes.readings);
        } else {
          setHistory(null);
          setLatest(null);
          setUnifiedSample([]);
        }
        setLastUpdated(new Date().toLocaleTimeString());
      } catch (err) {
        setError(extractApiError(err));
      } finally {
        setLoading(false);
      }
    },
    [selectedPatient]
  );

  useEffect(() => {
    loadMonitoringData(undefined, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const activeInterval = simStatus?.is_running ? Math.min(pollMs || 5000, 3000) : pollMs;
    if (activeInterval <= 0 || !selectedPatient) return;
    const timer = setInterval(() => {
      loadMonitoringData(selectedPatient, false);
    }, activeInterval);
    return () => clearInterval(timer);
  }, [pollMs, simStatus?.is_running, selectedPatient, loadMonitoringData]);

  const handleStartContinuousSimulation = async () => {
    setSimActionBusy(true);
    setError(null);
    setBannerMsg(null);
    try {
      setActiveSource("synthetic_simulation");
      const res = await startSimulation({
        patient_id: simPatientId.trim() || "sim_stream_01",
        interval_minutes: simIntervalMin,
        variability_pattern: simPattern,
        speed_multiplier: simSpeed,
        missing_rate: simMissingPct / 100,
        seed_history_count: 36,
        seed: 42,
      });
      setSimStatus(res);
      await refreshSimStatus();
      setBannerMsg(
        `Started continuous synthetic CGM simulation (${res.variability_pattern}, ${res.interval_minutes}-min cadence at ${res.speed_multiplier}x speed). ${res.notice}`
      );
      await loadMonitoringData(res.patient_id, false);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSimActionBusy(false);
    }
  };

  const handleStopSimulation = async () => {
    setSimActionBusy(true);
    setError(null);
    try {
      const res = await stopSimulation();
      setSimStatus(res);
      await refreshSimStatus();
      setBannerMsg(
        `Stopped synthetic simulation (${res.readings_generated} readings generated, ${res.readings_dropped_simulated_gap} simulated dropout(s)).`
      );
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSimActionBusy(false);
    }
  };

  const handleApplySimConfig = async () => {
    setSimActionBusy(true);
    setError(null);
    try {
      const res = await configureSimulation({
        patient_id: simPatientId.trim() || "sim_stream_01",
        interval_minutes: simIntervalMin,
        variability_pattern: simPattern,
        speed_multiplier: simSpeed,
        missing_rate: simMissingPct / 100,
        seed_history_count: 36,
      });
      setSimStatus(res);
      setBannerMsg(
        `Updated simulation config: ${res.interval_minutes}-min interval, ${res.speed_multiplier}x speed, ${res.variability_pattern} pattern.`
      );
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSimActionBusy(false);
    }
  };

  const handleOneShotDemo = async () => {
    setSimActionBusy(true);
    setError(null);
    setBannerMsg(null);
    try {
      setActiveSource("synthetic_simulation");
      const res = await syncCgmData({
        mode: "simulated",
        patient_id: simPatientId.trim() || "sim_stream_01",
        count: 96,
        profile: simPattern === "high_variability" ? "t2dm_early" : simPattern,
      });
      setBannerMsg(
        `Generated ${res.records_persisted} one-shot synthetic CGM readings for ${res.patient_id}.`
      );
      await loadMonitoringData(res.patient_id, false);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSimActionBusy(false);
    }
  };

  const handleNightscoutSync = async () => {
    setSimActionBusy(true);
    setError(null);
    setBannerMsg(null);
    try {
      setActiveSource("nightscout");
      const targetPid = selectedPatient || "nightscout_patient_01";
      const res = await syncCgmData({
        mode: "nightscout",
        patient_id: targetPid,
        count: 288,
      });
      setBannerMsg(
        `Synchronized ${res.records_persisted} Nightscout CGM readings for ${res.patient_id}.`
      );
      await loadMonitoringData(res.patient_id, true);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setSimActionBusy(false);
    }
  };

  const handleCsvUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) {
      setError("Select a .csv, .tsv, or .xlsx CGM file to upload.");
      return;
    }
    const ext = uploadFile.name.split(".").pop()?.toLowerCase();
    if (!ext || !["csv", "tsv", "xlsx", "xls"].includes(ext)) {
      setError("Invalid file format. Please upload a .csv, .tsv, or .xlsx file.");
      return;
    }
    setUploading(true);
    setError(null);
    setBannerMsg(null);
    try {
      if (!uploadSimulated) setActiveSource("public_dataset");
      const formData = new FormData();
      formData.append("file", uploadFile);
      if (uploadPatientId.trim()) {
        formData.append("patient_id", uploadPatientId.trim());
      }
      formData.append("is_simulated", String(uploadSimulated));
      const res = await uploadCgmCsv(formData);
      const targetPid =
        res.preprocessing_report.patients_processed[0] || uploadPatientId.trim() || selectedPatient;
      setBannerMsg(
        `Uploaded ${res.filename}: persisted ${res.records_persisted} readings (${res.records_skipped_existing} existing skipped, ${res.preprocessing_report.total_duplicates_removed} duplicates removed, ${res.preprocessing_report.total_missing_intervals_detected} gap(s) detected).`
      );
      setUploadFile(null);
      await loadMonitoringData(targetPid, false);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setUploading(false);
    }
  };

  const timeSeriesData = useMemo(
    () =>
      history?.readings.map((r) => ({
        time: new Date(r.recorded_at).toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
        fullTime: new Date(r.recorded_at).toLocaleString(),
        glucose: r.glucose_mg_dl,
      })) ?? [],
    [history]
  );

  const dailyPatternData = useMemo(() => {
    if (!history || history.readings.length === 0) return [];
    const buckets: Record<number, number[]> = {};
    for (const r of history.readings) {
      const h = new Date(r.recorded_at).getHours();
      if (!buckets[h]) buckets[h] = [];
      buckets[h].push(r.glucose_mg_dl);
    }
    return Object.keys(buckets)
      .map(Number)
      .sort((a, b) => a - b)
      .map((hour) => {
        const vals = buckets[hour];
        const mean = vals.reduce((s, v) => s + v, 0) / vals.length;
        return {
          hourLabel: `${String(hour).padStart(2, "0")}:00`,
          mean: Number(mean.toFixed(1)),
          min: Number(Math.min(...vals).toFixed(1)),
          max: Number(Math.max(...vals).toFixed(1)),
        };
      });
  }, [history]);

  const tirData = useMemo(() => {
    if (!history) return [];
    const m = history.metrics;
    return [
      { name: "Below Range (<70)", pct: m.time_below_70_pct ?? 0, color: "#DC2626" },
      { name: "In Range (70–180)", pct: m.time_in_range_70_180_pct ?? 0, color: "#0D9488" },
      { name: "Above Range (>180)", pct: m.time_above_180_pct ?? 0, color: "#D97706" },
    ];
  }, [history]);

  const hasSimulatedReadings = Boolean(
    latest?.is_simulated || history?.readings.some((r) => r.is_simulated)
  );

  return (
    <div className="space-y-6">
      {/* Header & Polling */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">
            Live CGM Acquisition &amp; Monitoring
          </h2>
          <p className="text-sm text-slate-500">
            Switch between Public Datasets, Nightscout API, and the Synthetic CGM Simulation Engine.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedPatient}
            onChange={(e) => {
              setSelectedPatient(e.target.value);
              loadMonitoringData(e.target.value, false);
            }}
            aria-label="Select monitored patient"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800"
          >
            {patients.length === 0 && <option value="">No patients yet</option>}
            {patients.map((p) => (
              <option key={p.external_patient_id} value={p.external_patient_id}>
                {p.external_patient_id} {p.is_synthetic ? "(Synthetic)" : "(Real/Cohort)"}
              </option>
            ))}
          </select>

          <select
            value={pollMs}
            onChange={(e) => setPollMs(Number(e.target.value))}
            aria-label="Refresh interval"
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-700"
          >
            <option value={10000}>Auto-refresh: 10s</option>
            <option value={30000}>Auto-refresh: 30s</option>
            <option value={0}>Auto-refresh: Off</option>
          </select>

          <button
            type="button"
            onClick={() => loadMonitoringData(selectedPatient || undefined, true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            <RefreshCw className="h-4 w-4" /> Sync View
          </button>
        </div>
      </div>

      {/* Explicit Data Source Tabs */}
      <div className="flex flex-wrap gap-2 rounded-xl border border-slate-200 bg-white p-2 shadow-xs">
        {(
          [
            { id: "public_dataset", label: "A. Public Dataset (CSV / XLSX)" },
            { id: "nightscout", label: "B. Nightscout REST API" },
            { id: "synthetic_simulation", label: "C. Synthetic CGM Simulator" },
          ] as Array<{ id: SourceType; label: string }>
        ).map((tab) => (
          <button
            key={tab.id}
            type="button"
            onClick={() => setActiveSource(tab.id)}
            className={`rounded-lg px-4 py-2 text-xs font-semibold transition-colors ${
              activeSource === tab.id
                ? "bg-blue-600 text-white"
                : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {hasSimulatedReadings && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
          <div>
            <span className="font-semibold">Synthetic Simulation Data Active:</span> Readings for{" "}
            <span className="font-mono font-semibold">{selectedPatient}</span> are marked{" "}
            <span className="font-mono">is_synthetic=true</span> and are strictly isolated from real
            sensor measurements and confirmed clinical diabetes labels.
          </div>
        </div>
      )}

      {error && <ErrorAlert message={error} />}
      {bannerMsg && <SuccessBanner message={bannerMsg} />}

      {/* 3 Acquisition Cards */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        {/* A. Public Dataset Upload */}
        <form
          onSubmit={handleCsvUpload}
          className={`rounded-xl border bg-white p-5 shadow-xs space-y-3 ${
            activeSource === "public_dataset" ? "border-blue-400 ring-1 ring-blue-100" : "border-slate-200"
          }`}
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900 inline-flex items-center gap-1.5">
              <Database className="h-4 w-4 text-blue-600" /> Public Dataset Ingestion
            </h3>
            <span className="text-[11px] font-medium text-teal-700">Preserves Provenance</span>
          </div>
          <input
            type="file"
            accept=".csv,.tsv,.xlsx,.xls"
            onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
            className="block w-full text-xs text-slate-600 file:mr-3 file:rounded-md file:border-0 file:bg-slate-100 file:px-2.5 file:py-1.5 file:text-xs file:font-semibold file:text-slate-700 hover:file:bg-slate-200"
          />
          <div className="flex items-center gap-2">
            <input
              type="text"
              value={uploadPatientId}
              onChange={(e) => setUploadPatientId(e.target.value)}
              placeholder="Fallback patient ID (optional)"
              className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs text-slate-800"
            />
            <label className="inline-flex items-center gap-1 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={uploadSimulated}
                onChange={(e) => setUploadSimulated(e.target.checked)}
              />
              Simulated
            </label>
          </div>
          <button
            type="submit"
            disabled={uploading || !uploadFile}
            className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-3 py-2 text-xs font-semibold text-white hover:bg-blue-700 disabled:opacity-50"
          >
            <Upload className="h-3.5 w-3.5" /> {uploading ? "Uploading..." : "Upload & Preprocess"}
          </button>
        </form>

        {/* B. Nightscout Integration */}
        <div
          className={`rounded-xl border bg-white p-5 shadow-xs space-y-3 ${
            activeSource === "nightscout" ? "border-blue-400 ring-1 ring-blue-100" : "border-slate-200"
          }`}
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Nightscout REST Integration</h3>
            {status?.nightscout_reachable ? (
              <span className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700">
                <Wifi className="h-3.5 w-3.5" /> Connected
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-500">
                <WifiOff className="h-3.5 w-3.5" />{" "}
                {status?.nightscout_configured ? "Unreachable" : "Not Configured"}
              </span>
            )}
          </div>
          <p className="text-xs text-slate-500">
            {status?.nightscout_status_message ||
              "Nightscout credentials are read exclusively on the backend via environment variables."}
          </p>
          <button
            type="button"
            disabled={simActionBusy || !status?.nightscout_configured}
            onClick={handleNightscoutSync}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg border border-blue-200 bg-blue-50 px-3 py-2 text-xs font-semibold text-blue-700 hover:bg-blue-100 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <CloudDownload className="h-4 w-4" /> Sync Paginated Nightscout Entries
          </button>
        </div>

        {/* C. Synthetic CGM Simulation Engine */}
        <div
          className={`rounded-xl border bg-white p-5 shadow-xs space-y-3 ${
            activeSource === "synthetic_simulation"
              ? "border-amber-400 ring-1 ring-amber-100"
              : "border-slate-200"
          }`}
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-900">Synthetic CGM Engine</h3>
            {simStatus?.is_running ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                <Radio className="h-3 w-3 animate-pulse" /> Streaming ({simStatus.readings_generated})
              </span>
            ) : (
              <span className="text-[11px] text-slate-500">Idle</span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <input
              type="text"
              value={simPatientId}
              onChange={(e) => setSimPatientId(e.target.value)}
              placeholder="Patient ID"
              className="rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs text-slate-800"
            />
            <select
              value={simPattern}
              onChange={(e) => setSimPattern(e.target.value as VariabilityPattern)}
              className="rounded-lg border border-slate-300 px-2 py-1.5 text-xs text-slate-800"
            >
              <option value="normoglycemic">Normoglycemic (Low Var)</option>
              <option value="prediabetic">Prediabetic (Moderate)</option>
              <option value="t2dm_early">Early T2DM (Elevated)</option>
              <option value="high_variability">High Variability (Brittle)</option>
            </select>
          </div>

          <div className="grid grid-cols-3 gap-2 text-[11px]">
            <div>
              <label className="text-slate-500">Interval (m)</label>
              <input
                type="number"
                min={1}
                max={60}
                value={simIntervalMin}
                onChange={(e) => setSimIntervalMin(Number(e.target.value))}
                className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </div>
            <div>
              <label className="text-slate-500">Speed</label>
              <select
                value={simSpeed}
                onChange={(e) => setSimSpeed(Number(e.target.value))}
                className="w-full rounded border border-slate-300 px-1.5 py-1 text-xs"
              >
                <option value={60}>60x (5s)</option>
                <option value={300}>300x (1s)</option>
                <option value={600}>600x (0.5s)</option>
                <option value={1}>1x (Live)</option>
              </select>
            </div>
            <div>
              <label className="text-slate-500">Dropout %</label>
              <input
                type="number"
                min={0}
                max={50}
                value={simMissingPct}
                onChange={(e) => setSimMissingPct(Number(e.target.value))}
                className="w-full rounded border border-slate-300 px-2 py-1 text-xs"
              />
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {!simStatus?.is_running ? (
              <button
                type="button"
                disabled={simActionBusy}
                onClick={handleStartContinuousSimulation}
                className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" /> Start Stream
              </button>
            ) : (
              <button
                type="button"
                disabled={simActionBusy}
                onClick={handleStopSimulation}
                className="flex-1 inline-flex items-center justify-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                <Square className="h-3.5 w-3.5" /> Stop Stream
              </button>
            )}
            <button
              type="button"
              disabled={simActionBusy}
              onClick={handleApplySimConfig}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              Configure
            </button>
            <button
              type="button"
              disabled={simActionBusy}
              onClick={handleOneShotDemo}
              className="rounded-lg border border-teal-200 bg-teal-50 px-2.5 py-1.5 text-xs font-medium text-teal-800 hover:bg-teal-100"
            >
              Generate Demo
            </button>
          </div>
        </div>
      </div>

      {loading ? (
        <LoadingState />
      ) : !history || history.total_readings === 0 ? (
        <EmptyState
          title="No Monitoring Data for Selected Patient"
          description="Upload a public dataset, connect Nightscout, or start the Synthetic CGM Engine above."
        />
      ) : (
        <>
          {/* Current Value + TIR / TAR / TBR */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs flex flex-col justify-between">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Current Glucose
                </span>
                {latest && (
                  <DataSourceBadge
                    isSimulated={latest.is_simulated}
                    source={latest.source_device}
                  />
                )}
              </div>
              <div className="my-4 flex items-baseline gap-3">
                <span className="text-4xl font-bold text-slate-900">
                  {latest ? latest.glucose_mg_dl : "—"}
                </span>
                <span className="text-sm font-medium text-slate-500">mg/dL</span>
                {latest?.trend_arrow && (
                  <span className="text-2xl font-semibold text-blue-600">
                    {latest.trend_arrow}
                  </span>
                )}
              </div>
              <div className="flex items-center justify-between text-xs text-slate-500 border-t border-slate-100 pt-3">
                <span className="inline-flex items-center gap-1">
                  <Clock className="h-3.5 w-3.5" />
                  {latest ? new Date(latest.recorded_at).toLocaleString() : "—"}
                </span>
                <span>Synced: {lastUpdated}</span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Time in / Above / Below Target Range
                  </h3>
                  <p className="text-xs text-slate-500">
                    Clinical reference: TBR &lt; 70 · TIR 70–180 · TAR &gt; 180 mg/dL
                  </p>
                </div>
                <span className="text-xs font-medium text-slate-600">
                  {history.total_readings} valid readings
                </span>
              </div>

              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 items-center">
                <div className="space-y-3">
                  {tirData.map((item) => (
                    <div key={item.name} className="space-y-1">
                      <div className="flex justify-between text-xs font-medium text-slate-700">
                        <span>{item.name}</span>
                        <span>{item.pct.toFixed(1)}%</span>
                      </div>
                      <div className="h-2.5 w-full rounded-full bg-slate-100 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${Math.min(100, item.pct)}%`, backgroundColor: item.color }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="h-40 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={tirData} layout="vertical" margin={{ left: 10, right: 20 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} unit="%" />
                      <YAxis type="category" dataKey="name" width={115} tick={{ fontSize: 10 }} />
                      <Tooltip formatter={(v) => [`${v}%`, "Percentage"]} />
                      <Bar dataKey="pct" radius={[0, 4, 4, 0]}>
                        {tirData.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>

          {/* Historical Glucose Graph */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Historical Glucose Stream
                </h3>
                <p className="text-xs text-slate-500">
                  Mean: {history.metrics.mean_mg_dl ?? "—"} mg/dL · CV:{" "}
                  {history.metrics.cv_percent ?? "—"}% · Missing intervals:{" "}
                  {history.missing_intervals.length}
                </p>
              </div>
              <span className="inline-flex items-center gap-1 text-xs text-slate-500">
                <Activity className="h-3.5 w-3.5 text-teal-600" />
                {history.start_time ? new Date(history.start_time).toLocaleDateString() : ""} –{" "}
                {history.end_time ? new Date(history.end_time).toLocaleDateString() : ""}
              </span>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={timeSeriesData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="time" tick={{ fontSize: 11, fill: "#64748B" }} minTickGap={28} />
                  <YAxis domain={[40, "auto"]} tick={{ fontSize: 11, fill: "#64748B" }} unit=" mg/dL" width={72} />
                  <Tooltip
                    formatter={(val) => [`${val} mg/dL`, "Glucose"]}
                    labelFormatter={(_label, payload) =>
                      payload?.[0]?.payload?.fullTime || _label
                    }
                  />
                  <ReferenceLine y={180} stroke="#D97706" strokeDasharray="4 4" />
                  <ReferenceLine y={70} stroke="#0D9488" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="glucose" stroke="#2563EB" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Daily Hourly Pattern */}
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-base font-semibold text-slate-900">
              Daily Glucose Pattern (Hourly Mean &amp; Range)
            </h3>
            <p className="mb-4 text-xs text-slate-500">
              Aggregated strictly across observed hours without fabricating missing time periods
            </p>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={dailyPatternData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="hourLabel" tick={{ fontSize: 11, fill: "#64748B" }} />
                  <YAxis domain={[40, "auto"]} tick={{ fontSize: 11, fill: "#64748B" }} unit=" mg/dL" width={72} />
                  <Tooltip />
                  <Area type="monotone" dataKey="max" stroke="none" fill="#DBEAFE" fillOpacity={0.6} name="Hourly Max" />
                  <Line type="monotone" dataKey="mean" stroke="#0D9488" strokeWidth={2.5} name="Hourly Mean" />
                  <Line type="monotone" dataKey="min" stroke="#94A3B8" strokeDasharray="3 3" dot={false} name="Hourly Min" />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Unified Schema Provenance Sample */}
          {unifiedSample.length > 0 && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
              <h3 className="text-sm font-semibold text-slate-900">
                Unified CGM Schema &amp; Provenance Sample (Latest Records)
              </h3>
              <p className="mb-3 text-xs text-slate-500">
                Normalized schema: patient_id · timestamp · glucose_value · glucose_unit · source_type · dataset_id · is_synthetic
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 uppercase text-slate-500">
                      <th className="py-2 pr-3">patient_id</th>
                      <th className="py-2 pr-3">timestamp</th>
                      <th className="py-2 pr-3">glucose_value</th>
                      <th className="py-2 pr-3">source_type</th>
                      <th className="py-2 pr-3">dataset_id</th>
                      <th className="py-2">is_synthetic</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {unifiedSample.slice(-6).reverse().map((rec, i) => (
                      <tr key={`${rec.timestamp}-${i}`}>
                        <td className="py-2 pr-3">{rec.patient_id}</td>
                        <td className="py-2 pr-3">{new Date(rec.timestamp).toLocaleString()}</td>
                        <td className="py-2 pr-3">
                          {rec.glucose_value} {rec.glucose_unit}
                        </td>
                        <td className="py-2 pr-3">{rec.source_type}</td>
                        <td className="py-2 pr-3">{rec.dataset_id}</td>
                        <td className="py-2">
                          <span
                            className={
                              rec.is_synthetic ? "text-amber-700 font-semibold" : "text-teal-700 font-semibold"
                            }
                          >
                            {String(rec.is_synthetic)}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
