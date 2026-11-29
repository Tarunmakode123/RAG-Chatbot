"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Coins,
  DatabaseZap,
  ExternalLink,
  Gauge,
  Moon,
  RefreshCw,
  ShieldCheck,
  Sun,
  ThumbsUp,
  Users,
} from "lucide-react";
import { ChatWidget } from "@/components/ChatWidget";
import { useTheme } from "@/hooks/useTheme";

interface SummaryMetrics {
  total_runs: number;
  throughput_per_hour?: number;
  latency_min_ms?: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_max_ms?: number;
  avg_latency_ms: number;
  embedding_tokens?: number;
  embedding_tokens_estimated?: boolean;
  prompt_tokens: number;
  combined_input_tokens?: number;
  output_tokens: number;
  reasoning_tokens?: number;
  gemini_output_tokens?: number;
  total_tokens: number;
  combined_total_tokens?: number;
  embedding_calls?: number;
  llm_calls?: number;
  total_api_calls?: number;
  llm_retries?: number;
  avg_tokens_per_query: number;
  estimated_cost_usd: number;
  cost_per_1k_queries_usd: number;
  error_count?: number;
  error_rate: number;
  guardrail_block_count: number;
  guardrail_block_rate: number;
  quota_blocked_count: number;
  cache_hits: number;
  cache_hit_rate: number;
  avg_best_score?: number | null;
  avg_similarity_score?: number | null;
  avg_raw_chunks?: number;
  avg_kept_chunks?: number;
  pruned_count?: number;
  pruned_rate?: number;
  not_found_count?: number;
  not_found_rate?: number;
  thumbs_count: number;
  thumbs_up_rate: number | null;
  avg_faithfulness: number | null;
  avg_answer_relevancy: number | null;
}

interface ModelBreakdownRow {
  model: string;
  role: string;
  calls: number;
  input_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

interface GovernanceConfig {
  daily_token_quota: number;
  rate_limit_per_minute: number;
  top_k: number;
  max_context_chunks: number;
  similarity_threshold: number;
  embed_model: string;
  llm_model: string;
  fast_model?: string;
}

interface UserBreakdownRow extends SummaryMetrics {
  user_hash: string;
}

interface RecentRun {
  run_id: string;
  run_url?: string;
  user_hash?: string;
  timestamp: string;
  latency_ms: number;
  embedding_tokens?: number;
  prompt_tokens?: number;
  combined_input_tokens?: number;
  output_tokens?: number;
  reasoning_tokens?: number;
  gemini_output_tokens?: number;
  total_tokens: number;
  combined_total_tokens?: number;
  embedding_calls?: number;
  llm_calls?: number;
  cache_status: string;
  model_used?: string;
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
  langsmith_project_url?: string;
  hours: number;
  langsmith_connected: boolean;
  langsmith_error: string | null;
  pricing_per_1m_usd: { input: number; output: number };
  governance?: GovernanceConfig;
  live_summary: SummaryMetrics;
  latency_distribution?: {
    under_500ms: number;
    ms_500_2000: number;
    ms_2000_5000: number;
    over_5000ms: number;
  };
  token_distribution?: {
    zero_tok: number;
    tok_1_600: number;
    tok_601_1000: number;
    over_1000_tok: number;
  };
  model_breakdown?: ModelBreakdownRow[];
  user_breakdown?: UserBreakdownRow[];
  experiments: Record<string, SummaryMetrics>;
  recent_runs: RecentRun[];
  benchmarks: {
    baseline: BenchmarkRecord | null;
    advanced: BenchmarkRecord | null;
  };
}

type DrilldownTab = "tokens" | "performance" | "rag" | "safety" | null;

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
  const [darkMode, toggleTheme] = useTheme();
  const [hours, setHours] = useState(168);
  const [autoSync, setAutoSync] = useState(true);
  const [loading, setLoading] = useState(true);
  const [data, setData] = useState<AnalyticsPayload | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [chatOpen, setChatOpen] = useState(false);
  const [activePanel, setActivePanel] = useState<DrilldownTab>("tokens");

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

  const langsmithUrl = data?.langsmith_project_url || "https://smith.langchain.com";
  const geminiUsageUrl = "https://aistudio.google.com/usage";
  const dist = data?.latency_distribution;
  const tokDist = data?.token_distribution;
  const totalRuns = Math.max(1, summary?.total_runs || 0);

  function togglePanel(tab: Exclude<DrilldownTab, null>) {
    setActivePanel((prev) => (prev === tab ? null : tab));
  }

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
            <a
              href={langsmithUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:border-teal-500 hover:text-teal-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200 dark:hover:text-teal-300"
            >
              <span>Verify in LangSmith</span>
              <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
            </a>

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
              onClick={toggleTheme}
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
          <div className="flex items-center gap-4">
            <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              {data?.synced_at
                ? `Last synced: ${new Date(data.synced_at).toLocaleTimeString()}`
                : "Loading..."}
            </span>
            <a
              href={langsmithUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-semibold text-teal-700 hover:underline dark:text-teal-400"
            >
              <span>Open LangSmith Project</span>
              <ExternalLink className="h-3 w-3" />
            </a>
          </div>
        </div>

        {errorMsg && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800 dark:border-rose-900 dark:bg-rose-950/40 dark:text-rose-200">
            {errorMsg}
          </div>
        )}

        {/* 4 Core Observability Pillars */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <button
            type="button"
            onClick={() => togglePanel("tokens")}
            className={`rounded-2xl border bg-white p-5 text-left shadow-sm transition dark:bg-slate-900 ${
              activePanel === "tokens"
                ? "border-teal-500 ring-2 ring-teal-500/20"
                : "border-slate-200/90 hover:border-teal-400 dark:border-slate-800"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Token &amp; Cost</span>
              <Coins className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? `${summary.avg_tokens_per_query}` : "—"}{" "}
              <span className="text-xs font-normal text-slate-500">tok/query</span>
            </div>
            <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span>
                ${summary?.cost_per_1k_queries_usd.toFixed(3) ?? "0.000"} / 1k · Quotas:{" "}
                {summary?.quota_blocked_count ?? 0}
              </span>
              <span className="inline-flex items-center gap-0.5 text-teal-700 dark:text-teal-400">
                Inspect
                {activePanel === "tokens" ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </span>
            </div>
          </button>

          <button
            type="button"
            onClick={() => togglePanel("performance")}
            className={`rounded-2xl border bg-white p-5 text-left shadow-sm transition dark:bg-slate-900 ${
              activePanel === "performance"
                ? "border-teal-500 ring-2 ring-teal-500/20"
                : "border-slate-200/90 hover:border-teal-400 dark:border-slate-800"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Performance</span>
              <Gauge className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? `${Math.round(summary.latency_p50_ms)} ms` : "—"}{" "}
              <span className="text-xs font-normal text-slate-500">
                / {summary ? `${Math.round(summary.latency_p95_ms)} ms` : "—"}
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span>
                {summary?.total_runs ?? 0} runs · Err: {fmtPct(summary?.error_rate)} · Retries:{" "}
                {summary?.llm_retries ?? 0}
              </span>
              <span className="inline-flex items-center gap-0.5 text-teal-700 dark:text-teal-400">
                Inspect
                {activePanel === "performance" ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </span>
            </div>
          </button>

          <button
            type="button"
            onClick={() => togglePanel("rag")}
            className={`rounded-2xl border bg-white p-5 text-left shadow-sm transition dark:bg-slate-900 ${
              activePanel === "rag"
                ? "border-teal-500 ring-2 ring-teal-500/20"
                : "border-slate-200/90 hover:border-teal-400 dark:border-slate-800"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>RAG Analytics</span>
              <DatabaseZap className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 text-2xl font-bold text-slate-900 dark:text-white">
              {summary?.avg_best_score !== null && summary?.avg_best_score !== undefined
                ? summary.avg_best_score.toFixed(3)
                : fmtPct(summary?.cache_hit_rate)}{" "}
              <span className="text-xs font-normal text-slate-500">
                {summary?.avg_best_score !== null && summary?.avg_best_score !== undefined
                  ? "best score"
                  : "cache hit"}
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span>
                Chunks: {summary?.avg_kept_chunks ?? 0}/{summary?.avg_raw_chunks ?? 0} · Cache:{" "}
                {summary?.cache_hits ?? 0}
              </span>
              <span className="inline-flex items-center gap-0.5 text-teal-700 dark:text-teal-400">
                Inspect
                {activePanel === "rag" ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </span>
            </div>
          </button>

          <button
            type="button"
            onClick={() => togglePanel("safety")}
            className={`rounded-2xl border bg-white p-5 text-left shadow-sm transition dark:bg-slate-900 ${
              activePanel === "safety"
                ? "border-teal-500 ring-2 ring-teal-500/20"
                : "border-slate-200/90 hover:border-teal-400 dark:border-slate-800"
            }`}
          >
            <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
              <span>Quality &amp; Safety</span>
              <ShieldCheck className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            </div>
            <div className="mt-2 flex items-baseline gap-2 text-2xl font-bold text-slate-900 dark:text-white">
              <span>{fmtPct(summary?.thumbs_up_rate)}</span>
              <span className="inline-flex items-center gap-1 text-xs font-normal text-slate-500">
                <ThumbsUp className="h-3 w-3" /> ({summary?.thumbs_count ?? 0})
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span>
                Blocks: {fmtPct(summary?.guardrail_block_rate)} · Faith:{" "}
                {summary?.avg_faithfulness !== null && summary?.avg_faithfulness !== undefined
                  ? summary.avg_faithfulness.toFixed(2)
                  : "—"}
              </span>
              <span className="inline-flex items-center gap-0.5 text-teal-700 dark:text-teal-400">
                Inspect
                {activePanel === "safety" ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
              </span>
            </div>
          </button>
        </section>

        {/* Pillar 2 Drill-Down: Performance (Latency, Throughput, Errors, Retries) */}
        {activePanel === "performance" && (
          <section className="rounded-2xl border border-teal-200/90 bg-white p-6 shadow-sm dark:border-teal-900/60 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4 dark:border-slate-800">
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  Performance Monitor (Latency, Throughput, Errors &amp; Retries)
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  Calculated from real LangSmith trace durations (<code className="font-mono">end_time - start_time</code>).
                </p>
              </div>
              <a
                href={langsmithUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
              >
                <span>Verify Latency in LangSmith</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>

            {/* Min / p50 / Avg / p95 / Max */}
            <div className="mt-4 grid gap-3 sm:grid-cols-5">
              {[
                { label: "Fastest (Min)", val: summary?.latency_min_ms },
                { label: "Median (p50)", val: summary?.latency_p50_ms },
                { label: "Mean (Avg)", val: summary?.avg_latency_ms },
                { label: "Tail (p95)", val: summary?.latency_p95_ms },
                { label: "Slowest (Max)", val: summary?.latency_max_ms },
              ].map((stat) => (
                <div
                  key={stat.label}
                  className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50"
                >
                  <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                    {stat.label}
                  </span>
                  <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                    {stat.val !== undefined ? `${Math.round(stat.val)} ms` : "—"}
                  </span>
                </div>
              ))}
            </div>

            {/* Throughput, Errors & Retries Strip */}
            <div className="mt-3 grid gap-3 sm:grid-cols-4">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 dark:border-slate-800 dark:bg-slate-800/30">
                <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  Throughput
                </span>
                <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary?.throughput_per_hour ?? 0} req/hr
                </span>
                <span className="mt-0.5 block font-mono text-[10px] text-slate-400">
                  Across {hours}h window
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 dark:border-slate-800 dark:bg-slate-800/30">
                <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  Total Requests
                </span>
                <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary?.total_runs ?? 0}
                </span>
                <span className="mt-0.5 block font-mono text-[10px] text-slate-400">
                  Root LangSmith runs
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 dark:border-slate-800 dark:bg-slate-800/30">
                <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  Error Rate
                </span>
                <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {fmtPct(summary?.error_rate)}
                </span>
                <span className="mt-0.5 block font-mono text-[10px] text-slate-400">
                  {summary?.error_count ?? 0} failed runs
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 dark:border-slate-800 dark:bg-slate-800/30">
                <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                  LLM JSON Retries
                </span>
                <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary?.llm_retries ?? 0}
                </span>
                <span className="mt-0.5 block font-mono text-[10px] text-slate-400">
                  Schema validation retries
                </span>
              </div>
            </div>

            {/* Latency Distribution */}
            {dist && (
              <div className="mt-4 grid gap-3 sm:grid-cols-4">
                {[
                  { label: "< 500 ms (Cache / Guardrail)", count: dist.under_500ms, color: "bg-emerald-500" },
                  { label: "500–2000 ms (Fast RAG)", count: dist.ms_500_2000, color: "bg-teal-500" },
                  { label: "2000–5000 ms (Standard)", count: dist.ms_2000_5000, color: "bg-amber-500" },
                  { label: "> 5000 ms (Slow Tail)", count: dist.over_5000ms, color: "bg-rose-500" },
                ].map((bucket) => {
                  const pct = Math.round((bucket.count / totalRuns) * 100);
                  return (
                    <div
                      key={bucket.label}
                      className="rounded-xl border border-slate-200/80 p-3 text-xs dark:border-slate-800"
                    >
                      <div className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                        <span>{bucket.label}</span>
                        <span className="font-mono font-bold">{bucket.count}</span>
                      </div>
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                        <div className={`h-full ${bucket.color}`} style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        )}

        {activePanel === "tokens" && summary && (
          <section className="rounded-2xl border border-teal-200/90 bg-white p-6 shadow-sm dark:border-teal-900/60 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4 dark:border-slate-800">
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  Admin Token &amp; Cost Monitor (All Users &amp; Models)
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  Exact token counts read from Gemini API{" "}
                  <code className="font-mono">usage_metadata</code> &amp; synced via LangSmith.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={geminiUsageUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
                >
                  <span>Verify in Gemini AI Studio</span>
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
                <a
                  href={langsmithUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 transition hover:border-teal-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
                >
                  <span>Verify in LangSmith</span>
                  <ExternalLink className="h-3.5 w-3.5" />
                </a>
              </div>
            </div>

            {/* Separate Component Cards + Combined Sum Cards */}
            {(() => {
              const embTok = summary.embedding_tokens ?? 0;
              const combinedInTok =
                summary.combined_input_tokens ?? embTok + summary.prompt_tokens;
              const reasoningTok =
                summary.reasoning_tokens ??
                Math.max(0, summary.total_tokens - (summary.prompt_tokens + summary.output_tokens));
              const geminiOutTok =
                summary.gemini_output_tokens ?? summary.output_tokens + reasoningTok;
              const combinedTotalTok =
                summary.combined_total_tokens ?? embTok + summary.total_tokens;
              const embCalls = summary.embedding_calls ?? 0;
              const llmCalls = summary.llm_calls ?? 0;
              const totalCalls = summary.total_api_calls ?? embCalls + llmCalls;
              const embTag = summary.embedding_tokens_estimated ? "~est" : "exact";

              return (
                <>
                  {/* Row 1: All 4 Separate Raw Token Components */}
                  <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {[
                      {
                        label: "a. Retrieval (Embedding) Tokens",
                        val: embTok.toLocaleString(),
                        hint: `gemini-embedding-001 (${embTag})`,
                      },
                      {
                        label: "b.1 Generator Prompt Tokens",
                        val: summary.prompt_tokens.toLocaleString(),
                        hint: "gemini-2.5-flash input",
                      },
                      {
                        label: "b.2 Generator Output (Visible)",
                        val: summary.output_tokens.toLocaleString(),
                        hint: "candidates_token_count",
                      },
                      {
                        label: "b.3 Generator Reasoning Tokens",
                        val: reasoningTok.toLocaleString(),
                        hint: "total − (prompt + output)",
                      },
                    ].map((stat) => (
                      <div
                        key={stat.label}
                        className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50"
                      >
                        <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
                          {stat.label}
                        </span>
                        <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                          {stat.val}
                        </span>
                        <span className="mt-0.5 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
                          {stat.hint}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Row 2: Summed Totals & Cost */}
                  <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                    {[
                      {
                        label: "Combined Input (Retrieval + Prompt)",
                        val: combinedInTok.toLocaleString(),
                        hint: `${embTok} + ${summary.prompt_tokens} (AI Studio Input)`,
                      },
                      {
                        label: "Gemini Output (Visible + Reasoning)",
                        val: geminiOutTok.toLocaleString(),
                        hint: `${summary.output_tokens} + ${reasoningTok} (AI Studio Output)`,
                      },
                      {
                        label: "Grand Total (Retrieval + Generator)",
                        val: combinedTotalTok.toLocaleString(),
                        hint: `Retrieval ${embTok} + Generator ${summary.total_tokens} · Avg ${summary.avg_tokens_per_query}/q`,
                      },
                      {
                        label: "Est. Cost / 1k Queries",
                        val: `$${summary.cost_per_1k_queries_usd.toFixed(4)}`,
                        hint: "Billed on (ret + prompt + out + reas)",
                      },
                    ].map((stat) => (
                      <div
                        key={stat.label}
                        className="rounded-xl border border-teal-200/70 bg-teal-50/40 p-3 dark:border-teal-900/50 dark:bg-teal-950/20"
                      >
                        <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
                          {stat.label}
                        </span>
                        <span className="mt-1 block font-mono text-lg font-bold text-slate-900 dark:text-white">
                          {stat.val}
                        </span>
                        <span className="mt-0.5 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
                          {stat.hint}
                        </span>
                      </div>
                    ))}
                  </div>

                  {/* Separate Math Reconciliation & 2-Way RAG Gemini API Call Breakdown */}
                  <div className="mt-4 grid gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 dark:border-slate-800 dark:bg-slate-800/30">
                      <div className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                        Gemini AI Studio Token Addition (Retrieval + Generator)
                      </div>
                      <div className="mt-3 space-y-2 font-mono text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <span className="text-slate-600 dark:text-slate-300">
                            Combined Input (Retrieval + Generator)
                          </span>
                          <span className="font-semibold text-teal-700 dark:text-teal-300">
                            {embTok.toLocaleString()} + {summary.prompt_tokens.toLocaleString()} ={" "}
                            <span className="underline decoration-teal-500/60">
                              {combinedInTok.toLocaleString()}
                            </span>{" "}
                            (AI Studio Input)
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <span className="text-slate-600 dark:text-slate-300">
                            Visible Output + Reasoning (Generator)
                          </span>
                          <span className="font-semibold text-teal-700 dark:text-teal-300">
                            {summary.output_tokens.toLocaleString()} + {reasoningTok.toLocaleString()} ={" "}
                            <span className="underline decoration-teal-500/60">
                              {geminiOutTok.toLocaleString()}
                            </span>{" "}
                            (AI Studio Output)
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <span className="text-slate-600 dark:text-slate-300">
                            Reasoning Formula
                          </span>
                          <span className="text-slate-800 dark:text-slate-200">
                            {summary.total_tokens.toLocaleString()} − (
                            {summary.prompt_tokens.toLocaleString()} +{" "}
                            {summary.output_tokens.toLocaleString()}) = {reasoningTok.toLocaleString()}
                          </span>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <span className="text-slate-600 dark:text-slate-300">
                            Retrieval + Prompt + Visible + Reasoning
                          </span>
                          <span className="font-bold text-slate-900 dark:text-white">
                            {embTok.toLocaleString()} + {summary.prompt_tokens.toLocaleString()} +{" "}
                            {summary.output_tokens.toLocaleString()} + {reasoningTok.toLocaleString()} ={" "}
                            {combinedTotalTok.toLocaleString()} Total
                          </span>
                        </div>
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-4 dark:border-slate-800 dark:bg-slate-800/30">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                          2-Way RAG Gemini Call Split
                        </span>
                        <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                          Total Calls: {totalCalls}
                        </span>
                      </div>
                      <div className="mt-3 space-y-2 text-xs">
                        <div className="flex items-center justify-between rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <div>
                            <span className="font-semibold text-slate-800 dark:text-slate-100">
                              a. Retrieval (Embedding) Call ({embTok.toLocaleString()} tok in)
                            </span>
                            <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                              <code className="font-mono">gemini-embedding-001</code> · counted via Gemini{" "}
                              <code className="font-mono">count_tokens</code>
                            </span>
                          </div>
                          <span className="font-mono text-sm font-bold text-slate-900 dark:text-white">
                            {embCalls} calls
                          </span>
                        </div>
                        <div className="flex items-center justify-between rounded-lg bg-white px-3 py-2 dark:bg-slate-900/70">
                          <div>
                            <span className="font-semibold text-slate-800 dark:text-slate-100">
                              b. Generator (LLM) Call ({summary.total_tokens.toLocaleString()} tok)
                            </span>
                            <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                              <code className="font-mono">gemini-2.5-flash</code> · {summary.prompt_tokens} in +{" "}
                              {summary.output_tokens} vis + {reasoningTok} reas
                            </span>
                          </div>
                          <span className="font-mono text-sm font-bold text-slate-900 dark:text-white">
                            {llmCalls} calls
                          </span>
                        </div>
                        <div className="flex items-center justify-between rounded-lg border border-dashed border-slate-300 bg-white/70 px-3 py-1.5 font-mono text-[11px] text-slate-600 dark:border-slate-700 dark:bg-slate-900/40 dark:text-slate-300">
                          <span>Combined RAG Gemini API Totals</span>
                          <span className="font-bold text-slate-900 dark:text-white">
                            {totalCalls} calls · {combinedTotalTok.toLocaleString()} tok
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                </>
              );
            })()}

            {/* Token Usage Distribution */}
            {tokDist && (
              <div className="mt-5 grid gap-3 sm:grid-cols-4">
                {[
                  { label: "0 tok (Cache / Guardrail)", count: tokDist.zero_tok, color: "bg-emerald-500" },
                  { label: "1–600 tok (Compressed)", count: tokDist.tok_1_600, color: "bg-teal-500" },
                  { label: "601–1000 tok (Standard)", count: tokDist.tok_601_1000, color: "bg-amber-500" },
                  { label: "> 1000 tok (Heavy / Multi-Doc)", count: tokDist.over_1000_tok, color: "bg-rose-500" },
                ].map((bucket) => {
                  const pct = Math.round((bucket.count / totalRuns) * 100);
                  return (
                    <div
                      key={bucket.label}
                      className="rounded-xl border border-slate-200/80 p-3 text-xs dark:border-slate-800"
                    >
                      <div className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                        <span>{bucket.label}</span>
                        <span className="font-mono font-bold">{bucket.count}</span>
                      </div>
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                        <div className={`h-full ${bucket.color}`} style={{ width: `${pct}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Budget & Spending Limit Status */}
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200/80 bg-slate-50/60 px-4 py-3 text-xs dark:border-slate-800 dark:bg-slate-800/40">
              <span className="text-slate-600 dark:text-slate-300">
                Daily Per-User Budget:{" "}
                <strong className="font-mono text-slate-900 dark:text-white">
                  {(data?.governance?.daily_token_quota ?? 15000).toLocaleString()} tok/day
                </strong>{" "}
                · Rate Limit:{" "}
                <strong className="font-mono text-slate-900 dark:text-white">
                  {data?.governance?.rate_limit_per_minute ?? 20} req/min
                </strong>
              </span>
              <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                Quota Blocks: {summary.quota_blocked_count} · Est. Spend: $
                {summary.estimated_cost_usd.toFixed(5)}
              </span>
            </div>
          </section>
        )}

        {/* Pillar 3 Drill-Down: RAG Analytics (Retrieval, Chunks, Pruning, Cache) */}
        {activePanel === "rag" && summary && (
          <section className="rounded-2xl border border-teal-200/90 bg-white p-6 shadow-sm dark:border-teal-900/60 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4 dark:border-slate-800">
              <div>
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  RAG Analytics (Retrieval, Chunks, Score Pruning &amp; Cache)
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  Tracks Pinecone vector search similarity, score-gap context pruning, unanswerable fallback rate, and 2-tier cache hits.
                </p>
              </div>
              <a
                href={langsmithUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
              >
                <span>Inspect Retrieval Spans</span>
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
            <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5 text-xs">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Avg Best Similarity</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary.avg_best_score !== null && summary.avg_best_score !== undefined
                    ? summary.avg_best_score.toFixed(3)
                    : "—"}
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  Threshold ≥ {data?.governance?.similarity_threshold ?? 0.62}
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Chunks Kept / Raw</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary.avg_kept_chunks ?? 0} / {summary.avg_raw_chunks ?? 0}
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  top_k={data?.governance?.top_k ?? 6} · cap={data?.governance?.max_context_chunks ?? 4}
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Context Pruning Rate</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {fmtPct(summary.pruned_rate)}
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  {summary.pruned_count ?? 0} pruned runs
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Pinecone Cache Hit</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {fmtPct(summary.cache_hit_rate)}
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  {summary.cache_hits} exact + semantic hits
                </span>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Not-Found / Abstain</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {fmtPct(summary.not_found_rate)}
                </p>
                <span className="font-mono text-[10px] text-slate-400">
                  {summary.not_found_count ?? 0} ungrounded queries
                </span>
              </div>
            </div>
          </section>
        )}

        {/* Pillar 4 Drill-Down: Quality & Safety */}
        {activePanel === "safety" && summary && (
          <section className="rounded-2xl border border-teal-200/90 bg-white p-6 shadow-sm dark:border-teal-900/60 dark:bg-slate-900">
            <h2 className="text-base font-bold text-slate-900 dark:text-white">
              Quality, Groundedness &amp; Safety
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Combines prompt-injection / off-topic guardrails, PII redaction, user feedback, and online faithfulness &amp; relevancy scores.
            </p>
            <div className="mt-4 grid gap-3 sm:grid-cols-4 text-xs">
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Guardrail Blocks</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary.guardrail_block_count}{" "}
                  <span className="text-xs font-normal text-slate-500">
                    ({fmtPct(summary.guardrail_block_rate)})
                  </span>
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">User Feedback (👍)</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {fmtPct(summary.thumbs_up_rate)}{" "}
                  <span className="text-xs font-normal text-slate-500">
                    ({summary.thumbs_count})
                  </span>
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Online Faithfulness</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary.avg_faithfulness !== null ? summary.avg_faithfulness.toFixed(3) : "—"}
                </p>
              </div>
              <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                <span className="text-slate-500 dark:text-slate-400">Answer Relevancy</span>
                <p className="mt-1 font-mono text-lg font-bold text-slate-900 dark:text-white">
                  {summary.avg_answer_relevancy !== null
                    ? summary.avg_answer_relevancy.toFixed(3)
                    : "—"}
                </p>
              </div>
            </div>
          </section>
        )}

        {/* Pillar 5 (Full Width): Admin & User Analytics */}
        <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4 dark:border-slate-800">
            <div>
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-teal-700 dark:text-teal-400" />
                <h2 className="text-base font-bold text-slate-900 dark:text-white">
                  Admin &amp; User Analytics
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Per-user consumption, model usage split, daily quotas, spending limits, and usage trends.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
              <span className="rounded-lg bg-slate-100 px-2.5 py-1 dark:bg-slate-800">
                Quota: {(data?.governance?.daily_token_quota ?? 15000).toLocaleString()} tok/day
              </span>
              <span className="rounded-lg bg-slate-100 px-2.5 py-1 dark:bg-slate-800">
                Rate: {data?.governance?.rate_limit_per_minute ?? 20} req/min
              </span>
              <span className="rounded-lg bg-slate-100 px-2.5 py-1 dark:bg-slate-800">
                Rates: ${data?.pricing_per_1m_usd.input ?? 0.15}/1M in · $
                {data?.pricing_per_1m_usd.output ?? 0.6}/1M out
              </span>
            </div>
          </div>

          {/* Per-Model Usage Breakdown (Matches AI Studio "Usage per model") */}
          <div className="mt-5">
            <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
              Usage Per Model (Retrieval vs. Generator)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-4">Model</th>
                    <th className="py-2 pr-4">RAG Role</th>
                    <th className="py-2 pr-4">Calls</th>
                    <th className="py-2 pr-4">Input Tokens</th>
                    <th className="py-2 pr-4">Output (Visible)</th>
                    <th className="py-2 pr-4">Reasoning</th>
                    <th className="py-2 pr-4">Total Tokens</th>
                    <th className="py-2">Est. Cost</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {(!data?.model_breakdown || data.model_breakdown.length === 0) && (
                    <tr>
                      <td colSpan={8} className="py-3 text-center text-slate-500">
                        No model usage recorded in this window yet.
                      </td>
                    </tr>
                  )}
                  {data?.model_breakdown?.map((m) => (
                    <tr key={`${m.role}-${m.model}`}>
                      <td className="py-2 pr-4 font-mono font-semibold text-slate-800 dark:text-slate-100">
                        {m.model}
                      </td>
                      <td className="py-2 pr-4 text-slate-600 dark:text-slate-300">{m.role}</td>
                      <td className="py-2 pr-4 font-mono">{m.calls}</td>
                      <td className="py-2 pr-4 font-mono">{m.input_tokens.toLocaleString()}</td>
                      <td className="py-2 pr-4 font-mono">{m.output_tokens.toLocaleString()}</td>
                      <td className="py-2 pr-4 font-mono text-amber-700 dark:text-amber-300">
                        {m.reasoning_tokens.toLocaleString()}
                      </td>
                      <td className="py-2 pr-4 font-mono font-semibold">
                        {m.total_tokens.toLocaleString()}
                      </td>
                      <td className="py-2 font-mono">${m.estimated_cost_usd.toFixed(5)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Unified Per-User Consumption, Latency, Quota & Cost Table */}
          <div className="mt-6">
            <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
              Per-User Consumption, Latency &amp; Quota Breakdown (Anonymized IDs)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                    <th className="py-2 pr-4">User Hash</th>
                    <th className="py-2 pr-4">Requests</th>
                    <th className="py-2 pr-4">p50 / p95</th>
                    <th className="py-2 pr-4">Retrieval (Emb)</th>
                    <th className="py-2 pr-4">Gen Prompt</th>
                    <th className="py-2 pr-4">Output (Vis)</th>
                    <th className="py-2 pr-4">Reasoning</th>
                    <th className="py-2 pr-4">Grand Total</th>
                    <th className="py-2 pr-4">Calls (Ret / Gen)</th>
                    <th className="py-2 pr-4">Est. Cost</th>
                    <th className="py-2">Quota Blocks</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                  {(!data?.user_breakdown || data.user_breakdown.length === 0) && (
                    <tr>
                      <td colSpan={11} className="py-4 text-center text-slate-500">
                        No user activity recorded in this window yet.
                      </td>
                    </tr>
                  )}
                  {data?.user_breakdown?.map((u) => {
                    const uEmb = u.embedding_tokens ?? 0;
                    const uReasoning =
                      u.reasoning_tokens ??
                      Math.max(0, u.total_tokens - (u.prompt_tokens + u.output_tokens));
                    const uGrandTotal = u.combined_total_tokens ?? uEmb + u.total_tokens;
                    return (
                      <tr key={u.user_hash}>
                        <td className="py-2 pr-4 font-mono text-[11px] text-slate-700 dark:text-slate-200">
                          {u.user_hash}
                        </td>
                        <td className="py-2 pr-4 font-mono">{u.total_runs}</td>
                        <td className="py-2 pr-4 font-mono">
                          {Math.round(u.latency_p50_ms)} / {Math.round(u.latency_p95_ms)} ms
                        </td>
                        <td className="py-2 pr-4 font-mono">{uEmb.toLocaleString()}</td>
                        <td className="py-2 pr-4 font-mono">{u.prompt_tokens.toLocaleString()}</td>
                        <td className="py-2 pr-4 font-mono">{u.output_tokens.toLocaleString()}</td>
                        <td className="py-2 pr-4 font-mono text-amber-700 dark:text-amber-300">
                          {uReasoning.toLocaleString()}
                        </td>
                        <td className="py-2 pr-4 font-mono font-semibold">
                          {uGrandTotal.toLocaleString()}
                        </td>
                        <td className="py-2 pr-4 font-mono text-[11px]">
                          {u.embedding_calls ?? 0} / {u.llm_calls ?? 0}
                        </td>
                        <td className="py-2 pr-4 font-mono">${u.estimated_cost_usd.toFixed(5)}</td>
                        <td className="py-2 font-mono">{u.quota_blocked_count}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Before vs After Benchmark Comparison */}
        <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-4 dark:border-slate-800">
            <div>
              <h2 className="text-base font-bold text-slate-900 dark:text-white">
                Before vs. After Optimization Comparison (
                <code className="font-mono text-sm">v1-baseline</code> vs{" "}
                <code className="font-mono text-sm">v2-advanced</code>)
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
        </section>

        {/* Live Recent Runs Table */}
        <section className="rounded-2xl border border-slate-200/90 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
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
                  <th className="py-2.5 pr-4">Trace</th>
                  <th className="py-2.5 pr-4">User</th>
                  <th className="py-2.5 pr-4">Time</th>
                  <th className="py-2.5 pr-4">Latency</th>
                  <th className="py-2.5 pr-4">Tokens</th>
                  <th className="py-2.5 pr-4">Cache</th>
                  <th className="py-2.5 pr-4">Flags</th>
                  <th className="py-2.5">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {(!data?.recent_runs || data.recent_runs.length === 0) && (
                  <tr>
                    <td colSpan={8} className="py-8 text-center text-slate-500 dark:text-slate-400">
                      No traces found in this time window yet. Send a message in the chat widget
                      or run the baseline benchmark to see live updates here.
                    </td>
                  </tr>
                )}
                {data?.recent_runs.map((run) => (
                  <tr key={run.run_id} className="hover:bg-slate-50/70 dark:hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4 font-mono text-[11px]">
                      {run.run_url ? (
                        <a
                          href={run.run_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 font-semibold text-teal-700 hover:underline dark:text-teal-400"
                        >
                          <span>{run.run_id.slice(0, 8)}</span>
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      ) : (
                        <span className="text-slate-600 dark:text-slate-300">
                          {run.run_id.slice(0, 8)}
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      {(run.user_hash || "anon").slice(0, 8)}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-500 dark:text-slate-400">
                      {run.timestamp ? new Date(run.timestamp).toLocaleTimeString() : "—"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-800 dark:text-slate-200">
                      {Math.round(run.latency_ms)} ms
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-800 dark:text-slate-200">
                      <span>{run.combined_total_tokens ?? run.total_tokens}</span>
                      {(run.combined_total_tokens ?? run.total_tokens) > 0 &&
                        run.prompt_tokens !== undefined && (
                          <span className="block text-[10px] text-slate-400 dark:text-slate-500">
                            {run.embedding_tokens ?? 0}ret + {run.prompt_tokens}p + {run.output_tokens ?? 0}v +{" "}
                            {run.reasoning_tokens ?? 0}r
                          </span>
                        )}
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
                        {run.flags.length === 0 && <span className="text-slate-400">clean</span>}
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
