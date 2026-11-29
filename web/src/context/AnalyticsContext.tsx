"use client";

import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import type { AnalyticsPayload } from "@/types/analytics";

interface AnalyticsContextValue {
  hours: number;
  setHours: React.Dispatch<React.SetStateAction<number>>;
  autoSync: boolean;
  setAutoSync: React.Dispatch<React.SetStateAction<boolean>>;
  loading: boolean;
  data: AnalyticsPayload | null;
  errorMsg: string | null;
  fetchMetrics: (forceRefresh?: boolean) => Promise<void>;
  chatOpen: boolean;
  setChatOpen: React.Dispatch<React.SetStateAction<boolean>>;
  langsmithUrl: string;
  geminiUsageUrl: string;
}

const AnalyticsContext = createContext<AnalyticsContextValue | null>(null);

export function AnalyticsProvider({ children }: { children: React.ReactNode }) {
  const [hours, setHours] = useState(168);
  const [autoSync, setAutoSync] = useState(true);
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<AnalyticsPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [chatOpen, setChatOpen] = useState(false);

  const fetchMetrics = useCallback(
    async (forceRefresh = false) => {
      try {
        setErrorMsg(null);
        const res = await fetch(
          `/api/metrics?hours=${hours}&refresh=${forceRefresh ? "true" : "false"}`,
          { cache: "no-store" }
        );
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const json = (await res.json()) as AnalyticsPayload;
        setData(json);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to load telemetry");
      } finally {
        setLoading(false);
      }
    },
    [hours]
  );

  useEffect(() => {
    setLoading(true);
    void fetchMetrics(false);
  }, [fetchMetrics]);

  useEffect(() => {
    if (!autoSync) return;
    const id = window.setInterval(() => {
      void fetchMetrics(false);
    }, 15000);
    return () => window.clearInterval(id);
  }, [autoSync, fetchMetrics]);

  const langsmithUrl =
    data?.langsmith_project_url || "https://smith.langchain.com/";
  const geminiUsageUrl = "https://aistudio.google.com/usage";

  return (
    <AnalyticsContext.Provider
      value={{
        hours,
        setHours,
        autoSync,
        setAutoSync,
        loading,
        data,
        errorMsg,
        fetchMetrics,
        chatOpen,
        setChatOpen,
        langsmithUrl,
        geminiUsageUrl,
      }}
    >
      {children}
    </AnalyticsContext.Provider>
  );
}

export function useAnalytics(): AnalyticsContextValue {
  const ctx = useContext(AnalyticsContext);
  if (!ctx) {
    throw new Error("useAnalytics must be used inside AnalyticsProvider");
  }
  return ctx;
}
