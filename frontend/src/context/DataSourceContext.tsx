"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { fetchSimulationStatus } from "@/lib/api";
import type { SimulationStatusResponse, SourceType } from "@/types/api";

interface DataSourceContextValue {
  activeSource: SourceType;
  setActiveSource: (source: SourceType) => void;
  simStatus: SimulationStatusResponse | null;
  refreshSimStatus: () => Promise<void>;
}

const DataSourceContext = createContext<DataSourceContextValue>({
  activeSource: "synthetic_simulation",
  setActiveSource: () => {},
  simStatus: null,
  refreshSimStatus: async () => {},
});

export function DataSourceProvider({ children }: { children: React.ReactNode }) {
  const [activeSource, setActiveSourceState] = useState<SourceType>("synthetic_simulation");
  const [simStatus, setSimStatus] = useState<SimulationStatusResponse | null>(null);

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem("glyco_active_source");
      if (
        saved === "public_dataset" ||
        saved === "nightscout" ||
        saved === "synthetic_simulation"
      ) {
        setActiveSourceState(saved);
      }
    } catch {
      // Ignore storage access restrictions
    }
  }, []);

  const setActiveSource = useCallback((source: SourceType) => {
    setActiveSourceState(source);
    try {
      window.localStorage.setItem("glyco_active_source", source);
    } catch {
      // Ignore storage access restrictions
    }
  }, []);

  const refreshSimStatus = useCallback(async () => {
    try {
      const status = await fetchSimulationStatus();
      setSimStatus(status);
    } catch {
      // Keep previous status if offline
    }
  }, []);

  useEffect(() => {
    refreshSimStatus();
  }, [refreshSimStatus]);

  return (
    <DataSourceContext.Provider
      value={{ activeSource, setActiveSource, simStatus, refreshSimStatus }}
    >
      {children}
    </DataSourceContext.Provider>
  );
}

export function useDataSource() {
  return useContext(DataSourceContext);
}
