"use client";

import React from "react";
import { AlertCircle, CheckCircle2, Info, Loader2, ShieldAlert } from "lucide-react";

export function KpiCard({
  title,
  value,
  subtitle,
  icon,
  accent = "blue",
}: {
  title: string;
  value: string | number;
  subtitle?: string;
  icon?: React.ReactNode;
  accent?: "blue" | "teal" | "slate" | "amber" | "rose";
}) {
  const accentMap: Record<string, string> = {
    blue: "bg-blue-50 text-blue-700 border-blue-100",
    teal: "bg-teal-50 text-teal-700 border-teal-100",
    slate: "bg-slate-100 text-slate-700 border-slate-200",
    amber: "bg-amber-50 text-amber-700 border-amber-100",
    rose: "bg-rose-50 text-rose-700 border-rose-100",
  };

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-500">{title}</p>
          <p className="mt-2 text-2xl font-semibold text-slate-900">{value}</p>
          {subtitle && <p className="mt-1 text-xs text-slate-500">{subtitle}</p>}
        </div>
        {icon && (
          <div className={`rounded-lg border p-2.5 ${accentMap[accent]}`}>{icon}</div>
        )}
      </div>
    </div>
  );
}

export function RiskBadge({ tier }: { tier: string }) {
  const normalized = tier.toLowerCase();
  if (normalized === "high") {
    return (
      <span className="inline-flex items-center rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-xs font-semibold text-rose-700">
        High Risk Signal
      </span>
    );
  }
  if (normalized === "moderate") {
    return (
      <span className="inline-flex items-center rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-xs font-semibold text-amber-700">
        Moderate Risk Signal
      </span>
    );
  }
  return (
    <span className="inline-flex items-center rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 text-xs font-semibold text-teal-700">
      Low Risk Signal
    </span>
  );
}

export function DataSourceBadge({ isSimulated, source }: { isSimulated: boolean; source?: string }) {
  if (isSimulated) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-xs font-medium text-amber-800">
        Simulated Demo
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-medium text-blue-800">
      {source || "Device / Clinical"}
    </span>
  );
}

export function LoadingState({ message = "Loading clinical analytics..." }: { message?: string }) {
  return (
    <div className="flex items-center justify-center gap-3 rounded-xl border border-slate-200 bg-white p-10 text-sm text-slate-600">
      <Loader2 className="h-5 w-5 animate-spin text-blue-600" />
      <span>{message}</span>
    </div>
  );
}

export function ErrorAlert({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800 sm:flex-row sm:items-center sm:justify-between">
      <div className="flex items-start gap-2.5">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="self-start rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-700 hover:bg-rose-100"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
      <Info className="h-7 w-7 text-slate-400" />
      <h3 className="mt-3 text-sm font-semibold text-slate-900">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-500">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ResearchDisclaimerBanner({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-start gap-2.5 rounded-xl border border-blue-200 bg-blue-50/70 px-4 py-3 text-xs text-slate-700">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-blue-700" />
      <div>
        <span className="font-semibold text-slate-900">Research Screening Prototype:</span>{" "}
        {compact
          ? "This system is for research demonstration only and does not provide medical diagnoses or treatment advice."
          : "A CGM stream alone does not establish a Type-2 Diabetes diagnosis, and cross-sectional model scores are not validated individual prospective probabilities. Confirmed clinical testing (HbA1c, FPG, OGTT) is required."}
      </div>
    </div>
  );
}

export function SuccessBanner({ message }: { message: string }) {
  return (
    <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-xs font-medium text-teal-800">
      <CheckCircle2 className="h-4 w-4 shrink-0 text-teal-700" />
      <span>{message}</span>
    </div>
  );
}
