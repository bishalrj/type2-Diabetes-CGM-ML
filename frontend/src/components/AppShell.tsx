"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  AlertTriangle,
  BrainCircuit,
  Database,
  FileText,
  History,
  LayoutDashboard,
  Menu,
  Radio,
  ShieldCheck,
  Stethoscope,
  X,
} from "lucide-react";
import { DataSourceProvider, useDataSource } from "@/context/DataSourceContext";
import { fetchHealth } from "@/lib/api";
import type { SourceType } from "@/types/api";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/monitoring", label: "Live CGM Monitoring", icon: Activity },
  { href: "/prediction", label: "Diabetes Risk Prediction", icon: Stethoscope },
  { href: "/xai", label: "Explainable AI (XAI)", icon: BrainCircuit },
  { href: "/history", label: "Prediction History", icon: History },
  { href: "/reports", label: "Reports & PDF Export", icon: FileText },
];

const SOURCE_OPTIONS: Array<{
  value: SourceType;
  label: string;
  badgeText: string;
  isSynthetic: boolean;
}> = [
  {
    value: "public_dataset",
    label: "Public Dataset",
    badgeText: "Real Cohort Dataset",
    isSynthetic: false,
  },
  {
    value: "nightscout",
    label: "Nightscout",
    badgeText: "Authorized Nightscout API",
    isSynthetic: false,
  },
  {
    value: "synthetic_simulation",
    label: "Synthetic Simulation",
    badgeText: "Synthetic Data (Not Real Device)",
    isSynthetic: true,
  },
];

function ShellInner({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [apiHealthy, setApiHealthy] = useState<boolean | null>(null);
  const { activeSource, setActiveSource, simStatus } = useDataSource();

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) setApiHealthy(res.status === "healthy" && res.database_connected);
      })
      .catch(() => {
        if (active) setApiHealthy(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const currentSourceMeta =
    SOURCE_OPTIONS.find((o) => o.value === activeSource) ?? SOURCE_OPTIONS[2];

  const SidebarContent = (
    <div className="flex h-full flex-col justify-between bg-white border-r border-slate-200">
      <div>
        <div className="flex items-center gap-3 border-b border-slate-200 px-5 py-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-blue-600 text-white">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <p className="text-sm font-semibold leading-tight text-slate-900">
              GlycoExplain ML
            </p>
            <p className="text-[11px] text-slate-500">CGM T2D Research Suite</p>
          </div>
        </div>

        <nav className="space-y-1 p-3" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive =
              item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-blue-50 text-blue-700 border border-blue-100"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${isActive ? "text-blue-600" : "text-slate-400"}`}
                />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        {/* Sidebar Data Source Selector */}
        <div className="mx-3 mt-3 rounded-lg border border-slate-200 bg-slate-50 p-3 space-y-2">
          <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
            Acquisition Source
          </p>
          <select
            value={activeSource}
            onChange={(e) => setActiveSource(e.target.value as SourceType)}
            aria-label="Sidebar data source selector"
            className="w-full rounded-md border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
          >
            {SOURCE_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
          {simStatus?.is_running && (
            <p className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700">
              <Radio className="h-3 w-3 animate-pulse" /> Sim Streaming ({simStatus.speed_multiplier}x)
            </p>
          )}
        </div>
      </div>

      <div className="border-t border-slate-200 p-4 space-y-3">
        <div className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
          <span className="text-xs font-medium text-slate-600">FastAPI Backend</span>
          <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
            <span
              className={`h-2 w-2 rounded-full ${
                apiHealthy === null
                  ? "bg-slate-400"
                  : apiHealthy
                  ? "bg-teal-500"
                  : "bg-rose-500"
              }`}
            />
            <span className={apiHealthy ? "text-teal-700" : apiHealthy === false ? "text-rose-700" : "text-slate-500"}>
              {apiHealthy === null ? "Checking" : apiHealthy ? "Connected" : "Offline"}
            </span>
          </span>
        </div>

        <div className="flex items-start gap-2 text-[11px] text-slate-500">
          <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-600" />
          <span>Research prototype only. Not for clinical diagnosis.</span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block lg:w-64 lg:shrink-0 lg:sticky lg:top-0 lg:h-screen">
        {SidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileOpen(false)}
          />
          <div className="relative z-10 w-64 max-w-xs h-full">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded-md p-1 text-slate-500 hover:bg-slate-100"
              aria-label="Close navigation"
            >
              <X className="h-5 w-5" />
            </button>
            {SidebarContent}
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="sticky top-0 z-30 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white/95 backdrop-blur px-4 py-3 lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h1 className="text-sm font-semibold text-slate-900 sm:text-base">
                Explainable Type-2 Diabetes CGM Monitoring Framework
              </h1>
              <p className="hidden text-xs text-slate-500 sm:block">
                Multi-Source CGM Acquisition, Risk Stratification &amp; SHAP/LIME Interpretability
              </p>
            </div>
          </div>

          {/* Persistent Data-Source Selector & Indicator */}
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={activeSource}
              onChange={(e) => setActiveSource(e.target.value as SourceType)}
              aria-label="Header data source selector"
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-800"
            >
              {SOURCE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  Source: {opt.label}
                </option>
              ))}
            </select>

            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-semibold ${
                currentSourceMeta.isSynthetic
                  ? "border-amber-300 bg-amber-50 text-amber-800"
                  : "border-teal-200 bg-teal-50 text-teal-800"
              }`}
            >
              {currentSourceMeta.isSynthetic ? (
                <AlertTriangle className="h-3.5 w-3.5 text-amber-700" />
              ) : (
                <Database className="h-3.5 w-3.5 text-teal-700" />
              )}
              <span>{currentSourceMeta.badgeText}</span>
            </span>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto space-y-6">
          {children}
        </main>
      </div>
    </div>
  );
}

export default function AppShell({ children }: { children: React.ReactNode }) {
  return (
    <DataSourceProvider>
      <ShellInner>{children}</ShellInner>
    </DataSourceProvider>
  );
}
