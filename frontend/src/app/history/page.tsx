"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { BrainCircuit, FileText, RefreshCw, Search } from "lucide-react";
import { extractApiError, fetchPredictionHistory } from "@/lib/api";
import type { PredictionHistoryItem } from "@/types/api";
import {
  DataSourceBadge,
  EmptyState,
  ErrorAlert,
  LoadingState,
  RiskBadge,
} from "@/components/ui/StateCards";

export default function PredictionHistoryPage() {
  const [items, setItems] = useState<PredictionHistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters & sorting
  const [patientFilter, setPatientFilter] = useState("");
  const [tierFilter, setTierFilter] = useState<string>("all");
  const [xaiFilter, setXaiFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<"date_desc" | "date_asc" | "prob_desc" | "prob_asc">(
    "date_desc"
  );

  const loadHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchPredictionHistory({ limit: 200 });
      setItems(res.predictions);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadHistory();
  }, [loadHistory]);

  const filteredAndSorted = useMemo(() => {
    const query = patientFilter.trim().toLowerCase();
    const filtered = items.filter((item) => {
      if (query && !item.patient_id.toLowerCase().includes(query)) return false;
      if (tierFilter !== "all" && item.risk_tier.toLowerCase() !== tierFilter) return false;
      const expl = item.explanation_summary ?? {};
      const hasShap = Boolean((expl as Record<string, unknown>).shap);
      const hasLime = Boolean((expl as Record<string, unknown>).lime);
      if (xaiFilter === "has_shap" && !hasShap) return false;
      if (xaiFilter === "has_lime" && !hasLime) return false;
      if (xaiFilter === "has_both" && !(hasShap && hasLime)) return false;
      return true;
    });

    return [...filtered].sort((a, b) => {
      if (sortBy === "date_desc") {
        return new Date(b.predicted_at).getTime() - new Date(a.predicted_at).getTime();
      }
      if (sortBy === "date_asc") {
        return new Date(a.predicted_at).getTime() - new Date(b.predicted_at).getTime();
      }
      if (sortBy === "prob_desc") {
        return b.risk_probability - a.risk_probability;
      }
      return a.risk_probability - b.risk_probability;
    });
  }, [items, patientFilter, tierFilter, xaiFilter, sortBy]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Prediction History</h2>
          <p className="text-sm text-slate-500">
            Audit trail of risk screening runs, model versions, and cached SHAP/LIME explanations.
          </p>
        </div>
        <button
          type="button"
          onClick={loadHistory}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-100 self-start"
        >
          <RefreshCw className="h-4 w-4" /> Refresh
        </button>
      </div>

      {/* Filter & Sort Controls */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs sm:grid-cols-2 lg:grid-cols-4">
        <div className="relative">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={patientFilter}
            onChange={(e) => setPatientFilter(e.target.value)}
            placeholder="Filter by patient ID..."
            className="w-full rounded-lg border border-slate-300 pl-9 pr-3 py-2 text-sm"
          />
        </div>

        <select
          value={tierFilter}
          onChange={(e) => setTierFilter(e.target.value)}
          aria-label="Filter by risk tier"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
        >
          <option value="all">All Risk Tiers</option>
          <option value="low">Low Risk</option>
          <option value="moderate">Moderate Risk</option>
          <option value="high">High Risk</option>
        </select>

        <select
          value={xaiFilter}
          onChange={(e) => setXaiFilter(e.target.value)}
          aria-label="Filter by explanation availability"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
        >
          <option value="all">All Explanation States</option>
          <option value="has_shap">Has Cached SHAP</option>
          <option value="has_lime">Has Cached LIME</option>
          <option value="has_both">Has Both SHAP &amp; LIME</option>
        </select>

        <select
          value={sortBy}
          onChange={(e) =>
            setSortBy(
              e.target.value as "date_desc" | "date_asc" | "prob_desc" | "prob_asc"
            )
          }
          aria-label="Sort predictions"
          className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm"
        >
          <option value="date_desc">Sort: Newest First</option>
          <option value="date_asc">Sort: Oldest First</option>
          <option value="prob_desc">Sort: Highest Risk Score</option>
          <option value="prob_asc">Sort: Lowest Risk Score</option>
        </select>
      </div>

      {error && <ErrorAlert message={error} onRetry={loadHistory} />}

      {loading ? (
        <LoadingState />
      ) : filteredAndSorted.length === 0 ? (
        <EmptyState
          title="No Matching Predictions"
          description="No predictions matched your active filters, or no predictions have been generated yet."
          action={
            <Link
              href="/prediction"
              className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-700"
            >
              Run a Prediction
            </Link>
          }
        />
      ) : (
        <div className="rounded-xl border border-slate-200 bg-white shadow-xs overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-50 border-b border-slate-200 text-xs uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Patient</th>
                  <th className="px-4 py-3">Date &amp; Time</th>
                  <th className="px-4 py-3">Risk Estimate</th>
                  <th className="px-4 py-3">Model Version</th>
                  <th className="px-4 py-3">Explanations</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredAndSorted.map((row) => {
                  const expl = (row.explanation_summary ?? {}) as Record<string, unknown>;
                  const hasShap = Boolean(expl.shap);
                  const hasLime = Boolean(expl.lime);
                  return (
                    <tr key={row.id} className="hover:bg-slate-50">
                      <td className="px-4 py-3 font-mono text-xs text-slate-600">#{row.id}</td>
                      <td className="px-4 py-3">
                        <div className="font-medium text-slate-900">{row.patient_id}</div>
                        <div className="mt-0.5">
                          <DataSourceBadge isSimulated={row.is_simulated_input} />
                        </div>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-600">
                        {new Date(row.predicted_at).toLocaleString()}
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex items-center gap-2">
                          <span className="font-semibold text-slate-900">
                            {(row.risk_probability * 100).toFixed(1)}%
                          </span>
                          <RiskBadge tier={row.risk_tier} />
                        </div>
                      </td>
                      <td className="px-4 py-3 text-xs text-slate-600">
                        <div>{row.model_name ?? "—"}</div>
                        <div className="text-slate-400">{row.model_version ?? "—"}</div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="flex flex-wrap gap-1.5 text-[11px] font-medium">
                          <span
                            className={`rounded px-2 py-0.5 ${
                              hasShap
                                ? "bg-blue-50 text-blue-700 border border-blue-200"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            SHAP {hasShap ? "Ready" : "On Demand"}
                          </span>
                          <span
                            className={`rounded px-2 py-0.5 ${
                              hasLime
                                ? "bg-teal-50 text-teal-700 border border-teal-200"
                                : "bg-slate-100 text-slate-500"
                            }`}
                          >
                            LIME {hasLime ? "Ready" : "On Demand"}
                          </span>
                        </div>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            href={`/xai?prediction_id=${row.id}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-blue-700 hover:bg-blue-50"
                          >
                            <BrainCircuit className="h-3.5 w-3.5" /> XAI
                          </Link>
                          <Link
                            href={`/reports?prediction_id=${row.id}`}
                            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
                          >
                            <FileText className="h-3.5 w-3.5" /> PDF
                          </Link>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
