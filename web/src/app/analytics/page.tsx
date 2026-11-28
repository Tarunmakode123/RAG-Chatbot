"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  Coins,
  DatabaseZap,
  Gauge,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  ThumbsUp,
} from "lucide-react";
import { ChatWidget } from "@/components/ChatWidget";

interface SummaryMetrics {
  total_runs: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  avg_latency_ms: number;
  prompt_tokens: number;
  output_tokens: number;
  total_tokens: number;
  avg_tokens_per_query: number;
  estimated_cost_usd: number;
  cost_per_1k_queries_usd: number;
  error_rate: number;
  guardrail_block_count: number;
  guardrail_block_rate: number;
  quota_blocked_count: number;
  cache_hits: number;
  cache_hit_rate: number;
  thumbs_count: number;
  thumbs_up_rate: number | null;
  avg_faithfulness: number | null;
  avg_answer_relevancy: number | null;
}

interface RecentRun {
  run_id: string;
  timestamp: string;
  latency_ms: number;
  total_tokens: number;
  cache_status: string;
  flags: string[];
  tags: string[];
  error: boolean;
  thumbs_score: number | null;
}

interface BenchmarkRecord {
  version: string;
  items_evaluated: number;
  avg_tokens_per_query: number;
  est_cost_per_1k_usd: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  cache_hit_rate?: number;
  deepeval?: Record<string, number>;
}

interface AnalyticsPayload {
  synced_at: string;
  project: string;
  hours: number;
  langsmith_connected: boolean;
  langsmith_error: string | null;
  pricing_per_1m_usd: { input: number; output: number };
  live_summary: SummaryMetrics;
  experiments: Record<string, SummaryMetrics>;
  recent_runs: RecentRun[];
  benchmarks: {
    baseline: BenchmarkRecord | null;
    advanced: BenchmarkRecord | null;
  };
}

function pctDelta(before: number, after: number): string {
  if (!before) return "—";
  const diff = ((after - before) / before) * 100;
  const sign = diff > 0 ? "+" : "";
  return `${sign}${diff.toFixed(1)}%`;
}

function fmtPct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export default function AnalyticsPage() {
  const [darkMode, setDarkMode] = useState(false);
  const [hours, setHours] = useState(168);
  const [autoSync, setAutoSync] = useState(true);
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<AnalyticsPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [chatOpen, setChatOpen] = useState(false);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) root.classList.add("dark");
    else root.classList.remove("dark");
  }, [darkMode]);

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
      } catch {
        setErrorMsg("Could not load LangSmith analytics right now.");
      } finally {
        setLoading(false);
      }
    },
    [hours]
  );

  useEffect(() => {
    setLoading(true);
    void fetchMetrics(true);
  }, [fetchMetrics]);

  useEffect(() => {
    if (!autoSync) return;
    const timer = setInterval(() => {
      void fetchMetrics(true);
    }, 15000);
    return () => clearInterval(timer);
  }, [autoSync, fetchMetrics]);

  const summary = data?.live_summary;
  const expBaseline = data?.experiments?.["v1-baseline"];
  const expAdvanced = data?.experiments?.["v2-advanced"];
  const savedBaseline = data?.benchmarks?.baseline;
  const savedAdvanced = data?.benchmarks?.advanced;

  const beforeTokens = savedBaseline?.avg_tokens_per_query ?? expBaseline?.avg_tokens_per_query;
  const afterTokens = savedAdvanced?.avg_tokens_per_query ?? expAdvanced?.avg_tokens_per_query;
  const beforeP95 = savedBaseline?.latency_p95_ms ?? expBaseline?.latency_p95_ms;
  const afterP95 = savedAdvanced?.latency_p95_ms ?? expAdvanced?.latency_p95_ms;
  const beforeCost = savedBaseline?.est_cost_per_1k_usd ?? expBaseline?.cost_per_1k_queries_usd;
  const afterCost = savedAdvanced?.est_cost_per_1k_usd ?? expAdvanced?.cost_per_1k_queries_usd;

  return (
    <div className="flex min-h-screen flex-col">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-[#F7F6F2]/90 backdrop-blur-md dark:border-slate-800/80 dark:bg-[#090D16]/90">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Portal</span>
            </Link>
            <div>
              <div className="flex items-center gap-2">
                <BarChart3 className="h-4 w-4 text-teal-700 dark:text-teal-400" />
                <h1 className="text-sm font-bold tracking-tight text-slate-900 dark:text-white">
                  RAG Observability &amp; Cost Analytics
                </h1>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Synced with LangSmith{data?.project ? ` · Project: ${data.project}` : ""}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={hours}
              onChange={(e) => setHours(Number(e.target.value))}
              aria-label="Time window"
              className="rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              <option value={1}>Last 1 hour</option>
              <option value={24}>Last 24 hours</option>
              <option value={168}>Last 7 days</option>
              <option value={720}>Last 30 days</option>
            </select>

            <button
              type="button"
              onClick={() => setAutoSync((v) => !v)}
              className={`rounded-xl border px-3 py-1.5 text-xs font-semibold transition ${
                autoSync
                  ? "border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-800 dark:bg-emerald-950/40 dark:text-emerald-300"
                  : "border-slate-200 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
              }`}
            >
              {autoSync ? "Auto-Sync: ON (15s)" : "Auto-Sync: OFF"}
            </button>

            <button
              type="button"
              onClick={() => void fetchMetrics(true)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>Sync Now</span>
            </button>

            <button
              type="button"
              onClick={() => setDarkMode((prev) => !prev)}
              aria-label={darkMode ? "Switch to light theme" : "Switch to dark theme"}
              className="rounded-xl border border-slate-200 bg-white p-2 text-slate-700 shadow-sm transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            >
              {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      <main className="portal-grid-bg mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-8 sm:px-6">
        {/* Status Banner */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200/90 bg-white px-4 py-3 text-xs shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center gap-2">
            <span
              className={`h-2.5 w-2.5 rounded-full ${
                data?.langsmith_connected ? "bg-emerald-500" : "bg-amber-500"
              }`}
            />
            <span className="font-medium text-slate-800 dark:text-slate-200">
              {data?.langsmith_connected
                ? "LangSmith Connected (PII Scrubbing Active)"
                : "LangSmith API key not detected in this environment"}
            </span>
            {data?.langsmith_error && (
              <span className="text-rose-600 dark:text-rose-400">({data.langsmith_error})</span>
            )}
          </div>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            {data?.synced_at ? `Last synced: ${new Date(data.synced_at).toLocaleTimeString()}` : "Loading..."}
          </span>
        </div>

        {errorMsg && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* Headline KPI Cards */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Tokens &amp; Est. Cost</span>
              <Coins className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? `${summary.avg_tokens_per_query}` : "—"}{" "}
              <span className="text-xs font-normal text-slate-500">tok/query</span>
            </div>
            <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Total: {summary?.total_tokens.toLocaleString() ?? 0} · $
              {summary?.cost_per_1k_queries_usd.toFixed(3) ?? "0.000"} / 1k queries
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Latency (p50 / p95)</span>
              <Gauge className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? `${Math.round(summary.latency_p50_ms)} ms` : "—"}{" "}
              <span className="text-xs font-normal text-slate-500">
                / {summary ? `${Math.round(summary.latency_p95_ms)} ms` : "—"}
              </span>
            </div>
            <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Avg: {summary ? `${Math.round(summary.avg_latency_ms)} ms` : "—"} · Runs:{" "}
              {summary?.total_runs ?? 0}
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Cache &amp; Quota Savings</span>
              <DatabaseZap className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {fmtPct(summary?.cache_hit_rate)}
            </div>
            <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Cache hits: {summary?.cache_hits ?? 0} · Quota blocks: {summary?.quota_blocked_count ?? 0}
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Safety &amp; Quality</span>
              <ShieldCheck className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2 text-2xl font-bold text-slate-900 dark:text-white">
              <span>{fmtPct(summary?.thumbs_up_rate)}</span>
              <span className="inline-flex items-center gap-1 text-xs font-normal text-slate-500">
                <ThumbsUp className="h-3 w-3" /> ({summary?.thumbs_count ?? 0})
              </span>
            </div>
            <p className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Guardrail blocks: {fmtPct(summary?.guardrail_block_rate)} · Faithfulness:{" "}
              {summary?.avg_faithfulness !== null && summary?.avg_faithfulness !== undefined
                ? summary.avg_faithfulness.toFixed(2)
                : "—"}
            </p>
          </div>
        </section>

        {/* Before vs After Benchmark Comparison */}
        <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4 dark:border-slate-800">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Before vs. After Optimization Comparison (`v1-baseline` vs `v2-advanced`)
              </h2>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Compares controlled 41-item golden dataset runs (or LangSmith experiment tags).
              </p>
            </div>
            <span className="rounded-full bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {savedBaseline ? "Baseline captured" : "Awaiting Run 1"} ·{" "}
              {savedAdvanced ? "Optimized captured" : "Awaiting Run 2"}
            </span>
          </div>

          <div className="mt-5 grid gap-4 md:grid-cols-3">
            <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
              <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                Avg Tokens / Query
              </p>
              <div className="mt-2 flex items-baseline justify-between">
                <span className="font-mono text-sm text-slate-700 dark:text-slate-200">
                  {beforeTokens ?? "—"} → <strong>{afterTokens ?? "—"}</strong>
                </span>
                <span className="rounded-full bg-teal-50 px-2 py-0.5 font-mono text-xs font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                  {beforeTokens && afterTokens ? pctDelta(beforeTokens, afterTokens) : "Pending"}
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
              <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                Est. Cost / 1,000 Queries
              </p>
              <div className="mt-2 flex items-baseline justify-between">
                <span className="font-mono text-sm text-slate-700 dark:text-slate-200">
                  {beforeCost !== undefined ? `$${beforeCost.toFixed(3)}` : "—"} →{" "}
                  <strong>{afterCost !== undefined ? `$${afterCost.toFixed(3)}` : "—"}</strong>
                </span>
                <span className="rounded-full bg-teal-50 px-2 py-0.5 font-mono text-xs font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                  {beforeCost && afterCost ? pctDelta(beforeCost, afterCost) : "Pending"}
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
              <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                p95 Latency (ms)
              </p>
              <div className="mt-2 flex items-baseline justify-between">
                <span className="font-mono text-sm text-slate-700 dark:text-slate-200">
                  {beforeP95 ? `${Math.round(beforeP95)} ms` : "—"} →{" "}
                  <strong>{afterP95 ? `${Math.round(afterP95)} ms` : "—"}</strong>
                </span>
                <span className="rounded-full bg-teal-50 px-2 py-0.5 font-mono text-xs font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                  {beforeP95 && afterP95 ? pctDelta(beforeP95, afterP95) : "Pending"}
                </span>
              </div>
            </div>
          </div>

          {savedBaseline?.deepeval && (
            <div className="mt-4 grid gap-3 sm:grid-cols-4">
              {Object.entries(savedBaseline.deepeval).map(([metric, bVal]) => {
                const aVal = savedAdvanced?.deepeval?.[metric];
                return (
                  <div
                    key={metric}
                    className="rounded-xl border border-slate-200/70 px-3.5 py-2.5 text-xs dark:border-slate-800"
                  >
                    <span className="block font-mono text-[11px] text-slate-500">{metric}</span>
                    <span className="mt-1 block font-mono font-semibold text-slate-800 dark:text-slate-200">
                      {bVal.toFixed(3)} {aVal !== undefined ? `→ ${aVal.toFixed(3)}` : ""}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </section>

        {/* Live Recent Runs Table */}
        <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-teal-700 dark:text-teal-400" />
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Recent LangSmith Traces (Anonymized)
              </h2>
            </div>
            <button
              type="button"
              onClick={() => setChatOpen(true)}
              className="rounded-xl border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 transition hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300"
            >
              Test in Chat Widget →
            </button>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                  <th className="py-2.5 pr-4">Run ID</th>
                  <th className="py-2.5 pr-4">Time</th>
                  <th className="py-2.5 pr-4">Latency</th>
                  <th className="py-2.5 pr-4">Tokens</th>
                  <th className="py-2.5 pr-4">Cache</th>
                  <th className="py-2.5 pr-4">Flags / Tags</th>
                  <th className="py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {(!data?.recent_runs || data.recent_runs.length === 0) && (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-slate-500 dark:text-slate-400">
                      No traces found in this time window yet. Send a message in the chat widget
                      or run the baseline benchmark to see live updates here.
                    </td>
                  </tr>
                )}
                {data?.recent_runs.map((run) => (
                  <tr key={run.run_id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                      {run.run_id.slice(0, 8)}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-500 dark:text-slate-400">
                      {run.timestamp ? new Date(run.timestamp).toLocaleTimeString() : "—"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-800 dark:text-slate-200">
                      {Math.round(run.latency_ms)} ms
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-800 dark:text-slate-200">
                      {run.total_tokens}
                    </td>
                    <td className="py-2.5 pr-4">
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] font-semibold ${
                          run.cache_status === "miss"
                            ? "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-300"
                            : "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300"
                        }`}
                      >
                        {run.cache_status}
                      </span>
                    </td>
                    <td className="py-2.5 pr-4">
                      <div className="flex flex-wrap gap-1">
                        {run.flags.map((flag) => (
                          <span
                            key={flag}
                            className="rounded bg-amber-50 px-1.5 py-0.5 font-mono text-[10px] text-amber-800 dark:bg-amber-950/50 dark:text-amber-300"
                          >
                            {flag}
                          </span>
                        ))}
                        {run.flags.length === 0 && (
                          <span className="text-slate-400">clean</span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5">
                      {run.error ? (
                        <span className="text-rose-600 dark:text-rose-400">error</span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-emerald-700 dark:text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" /> ok
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </main>

      <ChatWidget
        isOpen={chatOpen}
        onOpenChange={setChatOpen}
        queuedPrompt={null}
        onConsumeQueuedPrompt={() => {}}
        onResponseReceived={() => {
          setTimeout(() => {
            void fetchMetrics(true);
          }, 1500);
        }}
      />
    </div>
  );
}
