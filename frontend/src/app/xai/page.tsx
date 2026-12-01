"use client";

import React, { Suspense, useCallback, useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import {
  BrainCircuit,
  CheckCircle2,
  GitCompare,
  RefreshCw,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  extractApiError,
  fetchGlobalXai,
  fetchLocalLime,
  fetchLocalShap,
  fetchPredictionHistory,
  fetchXaiComparison,
  resolveArtifactUrl,
} from "@/lib/api";
import type {
  GlobalSHAPResponse,
  LocalLIMEResponse,
  LocalSHAPResponse,
  PredictionHistoryItem,
  XAIComparisonResponse,
} from "@/types/api";
import {
  EmptyState,
  ErrorAlert,
  LoadingState,
  ResearchDisclaimerBanner,
  RiskBadge,
} from "@/components/ui/StateCards";

function XAIContent() {
  const searchParams = useSearchParams();
  const initialPidParam = searchParams.get("prediction_id");

  const [predictions, setPredictions] = useState<PredictionHistoryItem[]>([]);
  const [selectedPredId, setSelectedPredId] = useState<number | null>(
    initialPidParam ? Number(initialPidParam) : null
  );

  const [globalXai, setGlobalXai] = useState<GlobalSHAPResponse | null>(null);
  const [localShap, setLocalShap] = useState<LocalSHAPResponse | null>(null);
  const [localLime, setLocalLime] = useState<LocalLIMEResponse | null>(null);
  const [comparison, setComparison] = useState<XAIComparisonResponse | null>(null);

  const [loadingGlobal, setLoadingGlobal] = useState(true);
  const [loadingLocal, setLoadingLocal] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadGlobalAndPredictions = useCallback(async () => {
    setLoadingGlobal(true);
    setError(null);
    try {
      const [gRes, pRes] = await Promise.all([
        fetchGlobalXai(),
        fetchPredictionHistory({ limit: 50 }),
      ]);
      setGlobalXai(gRes);
      setPredictions(pRes.predictions);

      if (!selectedPredId && pRes.predictions.length > 0) {
        setSelectedPredId(pRes.predictions[0].id);
      }
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoadingGlobal(false);
    }
  }, [selectedPredId]);

  useEffect(() => {
    loadGlobalAndPredictions();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loadLocalExplanations = useCallback(async (predId: number) => {
    setLoadingLocal(true);
    setError(null);
    try {
      const [shapRes, limeRes] = await Promise.all([
        fetchLocalShap(predId, { top_n: 12 }),
        fetchLocalLime(predId, { num_features: 12 }),
      ]);
      setLocalShap(shapRes);
      setLocalLime(limeRes);

      const compRes = await fetchXaiComparison(predId, 10);
      setComparison(compRes);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoadingLocal(false);
    }
  }, []);

  useEffect(() => {
    if (selectedPredId) {
      loadLocalExplanations(selectedPredId);
    }
  }, [selectedPredId, loadLocalExplanations]);

  const globalChartData =
    globalXai?.top_features.slice(0, 12).map((f) => ({
      feature: f.feature,
      meanAbs: f.mean_abs_shap,
      trend: f.learned_direction_pattern,
    })) ?? [];

  const localShapChartData =
    localShap?.all_feature_contributions.slice(0, 12).map((c) => ({
      feature: c.feature,
      shap: c.shap_value,
      raw: c.raw_value,
    })) ?? [];

  const localLimeChartData =
    localLime?.most_influential_features.slice(0, 12).map((c) => ({
      rule: c.rule.length > 34 ? `${c.rule.slice(0, 32)}…` : c.rule,
      fullRule: c.rule,
      weight: c.weight,
    })) ?? [];

  const summaryBarUrl = resolveArtifactUrl(globalXai?.plots?.shap_summary_bar);
  const beeswarmUrl = resolveArtifactUrl(globalXai?.plots?.shap_beeswarm);
  const waterfallUrl = resolveArtifactUrl(localShap?.plots?.shap_waterfall);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Explainable AI (SHAP &amp; LIME)</h2>
          <p className="text-sm text-slate-500">
            Global feature importance, individual prediction attributions, and SHAP vs. LIME consistency.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {predictions.length > 0 && (
            <select
              value={selectedPredId ?? ""}
              onChange={(e) => setSelectedPredId(Number(e.target.value))}
              aria-label="Select prediction to explain"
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
            onClick={() => {
              loadGlobalAndPredictions();
              if (selectedPredId) loadLocalExplanations(selectedPredId);
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            <RefreshCw className="h-4 w-4" /> Refresh
          </button>
        </div>
      </div>

      <ResearchDisclaimerBanner compact />

      {error && <ErrorAlert message={error} />}

      {/* 1. Global SHAP Section */}
      {loadingGlobal ? (
        <LoadingState message="Loading global SHAP feature importance..." />
      ) : globalXai ? (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h3 className="text-base font-semibold text-slate-900 inline-flex items-center gap-2">
                <BrainCircuit className="h-4 w-4 text-blue-600" />
                Global SHAP Feature Importance ({globalXai.model_name} · {globalXai.model_version})
              </h3>
              <p className="text-xs text-slate-500">
                Explainer: {globalXai.explainer_type} · Evaluated on {globalXai.samples_evaluated}{" "}
                reference windows · {globalXai.cache_hit ? "Served from cache" : "Freshly computed"}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div>
              <p className="mb-2 text-xs font-semibold text-slate-700">
                Interactive Top-12 Mean |SHAP| Magnitude
              </p>
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={[...globalChartData].reverse()}
                    layout="vertical"
                    margin={{ left: 10, right: 20 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={165} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="meanAbs" name="Mean |SHAP|" fill="#2563EB" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4">
              {beeswarmUrl && (
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="mb-2 text-xs font-semibold text-slate-700">
                    SHAP Beeswarm Summary Plot
                  </p>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={beeswarmUrl}
                    alt="Global SHAP Beeswarm Plot"
                    className="w-full h-auto rounded"
                  />
                </div>
              )}
              {summaryBarUrl && !beeswarmUrl && (
                <div className="rounded-lg border border-slate-200 p-3">
                  <p className="mb-2 text-xs font-semibold text-slate-700">SHAP Summary Bar</p>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={summaryBarUrl}
                    alt="Global SHAP Summary Bar Plot"
                    className="w-full h-auto rounded"
                  />
                </div>
              )}
            </div>
          </div>

          <p className="text-xs text-slate-500">{globalXai.clinical_interpretation_note}</p>
        </div>
      ) : null}

      {/* 2. Local SHAP & LIME */}
      {!selectedPredId ? (
        <EmptyState
          title="No Saved Predictions to Explain"
          description="Run a prediction on the Diabetes Risk Prediction page first to inspect individual SHAP waterfall charts, LIME rules, and comparison metrics."
        />
      ) : loadingLocal ? (
        <LoadingState message={`Computing SHAP & LIME explanations for Prediction #${selectedPredId}...`} />
      ) : (
        <>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Local SHAP */}
            {localShap && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
                <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      SHAP Local Explanation (#{localShap.prediction_id})
                    </h3>
                    <p className="text-xs text-slate-500">
                      Patient: {localShap.patient_id} · Score:{" "}
                      {(localShap.model_probability * 100).toFixed(1)}% · Base:{" "}
                      {localShap.base_value}
                    </p>
                  </div>
                  <RiskBadge tier={localShap.predicted_risk_category} />
                </div>

                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={[...localShapChartData].reverse()}
                      layout="vertical"
                      margin={{ left: 10, right: 20 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="feature" width={155} tick={{ fontSize: 10 }} />
                      <ReferenceLine x={0} stroke="#0F172A" />
                      <Tooltip />
                      <Bar dataKey="shap" name="SHAP Value" radius={[0, 4, 4, 0]}>
                        {[...localShapChartData].reverse().map((entry) => (
                          <Cell
                            key={entry.feature}
                            fill={entry.shap >= 0 ? "#DC2626" : "#2563EB"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                {waterfallUrl && (
                  <div className="rounded-lg border border-slate-200 p-3">
                    <p className="mb-2 text-xs font-semibold text-slate-700">
                      SHAP Waterfall Chart
                    </p>
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={waterfallUrl}
                      alt="SHAP Waterfall Chart"
                      className="w-full h-auto rounded"
                    />
                  </div>
                )}

                <div className="rounded-lg border border-blue-100 bg-blue-50/70 p-3.5 text-xs text-slate-700 space-y-1">
                  <p className="font-semibold text-slate-900 inline-flex items-center gap-1.5">
                    <Sparkles className="h-3.5 w-3.5 text-blue-600" /> Interpretive Summary (SHAP)
                  </p>
                  <p>{localShap.clinical_interpretation.summary}</p>
                  <p className="text-[11px] text-slate-500">
                    {localShap.clinical_interpretation.non_causal_notice}
                  </p>
                </div>
              </div>
            )}

            {/* Local LIME */}
            {localLime && (
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
                <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                  <div>
                    <h3 className="text-base font-semibold text-slate-900">
                      LIME Local Explanation (#{localLime.prediction_id})
                    </h3>
                    <p className="text-xs text-slate-500">
                      Samples: {localLime.num_samples_used} · Surrogate R²:{" "}
                      <span className="font-semibold text-slate-800">
                        {localLime.local_fidelity_r2.toFixed(3)}
                      </span>{" "}
                      · Surrogate Prob: {(localLime.local_surrogate_prediction * 100).toFixed(1)}%
                    </p>
                  </div>
                  <RiskBadge tier={localLime.predicted_risk_category} />
                </div>

                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={[...localLimeChartData].reverse()}
                      layout="vertical"
                      margin={{ left: 10, right: 20 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis type="number" tick={{ fontSize: 11 }} />
                      <YAxis type="category" dataKey="rule" width={175} tick={{ fontSize: 10 }} />
                      <ReferenceLine x={0} stroke="#0F172A" />
                      <Tooltip
                        labelFormatter={(_l, p) => p?.[0]?.payload?.fullRule || _l}
                      />
                      <Bar dataKey="weight" name="LIME Weight" radius={[0, 4, 4, 0]}>
                        {[...localLimeChartData].reverse().map((entry) => (
                          <Cell
                            key={entry.fullRule}
                            fill={entry.weight >= 0 ? "#DC2626" : "#0D9488"}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
                  <div className="rounded-lg border border-rose-100 bg-rose-50/50 p-3">
                    <p className="font-semibold text-rose-800 mb-1.5">Positive Weights (+)</p>
                    <ul className="space-y-1 text-slate-700">
                      {localLime.positive_contributions.slice(0, 4).map((c) => (
                        <li key={c.rule} className="flex justify-between gap-2">
                          <span className="truncate font-mono text-[11px]">{c.rule}</span>
                          <span className="font-semibold text-rose-700">+{c.weight.toFixed(3)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="rounded-lg border border-teal-100 bg-teal-50/50 p-3">
                    <p className="font-semibold text-teal-800 mb-1.5">Negative Weights (-)</p>
                    <ul className="space-y-1 text-slate-700">
                      {localLime.negative_contributions.slice(0, 4).map((c) => (
                        <li key={c.rule} className="flex justify-between gap-2">
                          <span className="truncate font-mono text-[11px]">{c.rule}</span>
                          <span className="font-semibold text-teal-700">{c.weight.toFixed(3)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                <div className="rounded-lg border border-teal-100 bg-teal-50/70 p-3.5 text-xs text-slate-700 space-y-1">
                  <p className="font-semibold text-slate-900">Fidelity &amp; Interpretive Summary (LIME)</p>
                  <p>{localLime.confidence_note}</p>
                  <p>{localLime.clinical_interpretation.summary}</p>
                </div>
              </div>
            )}
          </div>

          {/* 3. SHAP vs LIME Comparison */}
          {comparison && (
            <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
                <div>
                  <h3 className="text-base font-semibold text-slate-900 inline-flex items-center gap-2">
                    <GitCompare className="h-4 w-4 text-blue-600" />
                    SHAP vs. LIME Consistency Comparison (Top {comparison.top_k})
                  </h3>
                  <p className="text-xs text-slate-500">
                    Shared top features: {comparison.overlap_count} · Jaccard:{" "}
                    {comparison.jaccard_similarity.toFixed(2)} · Direction Agreement:{" "}
                    {(comparison.direction_agreement_rate * 100).toFixed(0)}%
                    {comparison.spearman_rank_correlation !== null
                      ? ` · Spearman ρ: ${comparison.spearman_rank_correlation.toFixed(2)}`
                      : ""}
                  </p>
                </div>
                <span className="rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-semibold capitalize text-blue-800">
                  {comparison.consistency_level} Consistency
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 uppercase text-slate-500">
                      <th className="py-2 pr-3">Feature</th>
                      <th className="py-2 pr-3">SHAP Rank</th>
                      <th className="py-2 pr-3">SHAP Value</th>
                      <th className="py-2 pr-3">LIME Rank</th>
                      <th className="py-2 pr-3">LIME Weight</th>
                      <th className="py-2">Direction Match</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {comparison.feature_comparison.slice(0, 12).map((row) => (
                      <tr key={row.feature} className="hover:bg-slate-50">
                        <td className="py-2 pr-3 font-mono text-slate-800">{row.feature}</td>
                        <td className="py-2 pr-3">{row.shap_rank ?? "—"}</td>
                        <td className="py-2 pr-3 font-medium">
                          {row.shap_value !== null ? row.shap_value.toFixed(4) : "—"}
                        </td>
                        <td className="py-2 pr-3">{row.lime_rank ?? "—"}</td>
                        <td className="py-2 pr-3 font-medium">
                          {row.lime_weight !== null ? row.lime_weight.toFixed(4) : "—"}
                        </td>
                        <td className="py-2">
                          {row.direction_agrees === true ? (
                            <span className="inline-flex items-center gap-1 text-teal-700 font-medium">
                              <CheckCircle2 className="h-3.5 w-3.5" /> Agree
                            </span>
                          ) : row.direction_agrees === false ? (
                            <span className="inline-flex items-center gap-1 text-amber-700 font-medium">
                              <XCircle className="h-3.5 w-3.5" /> Diverge
                            </span>
                          ) : (
                            <span className="text-slate-400">Single method</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600">
                <p className="font-semibold text-slate-800 mb-1">
                  Why SHAP and LIME Explanations Can Differ
                </p>
                <ul className="list-disc pl-4 space-y-1">
                  {comparison.why_shap_and_lime_differ.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function ExplainableAIPage() {
  return (
    <Suspense fallback={<LoadingState message="Initializing Explainable AI view..." />}>
      <XAIContent />
    </Suspense>
  );
}
