"use client";

import React from "react";
import Link from "next/link";
import {
  ArrowRight,
  Coins,
  DatabaseZap,
  ExternalLink,
  Gauge,
  ShieldCheck,
} from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

export default function AnalyticsOverviewPage() {
  const { data, setChatOpen } = useAnalytics();
  const summary = data?.live_summary;
  const combinedTotal =
    summary?.combined_total_tokens ??
    (summary ? (summary.embedding_tokens ?? 0) + summary.total_tokens : 0);

  return (
    <div className="space-y-6">
      {/* Executive 4-Card Strip (Each Opens Its Own Dedicated Page) */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Link
          href="/analytics/tokens"
          className="group rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm transition hover:border-teal-500 hover:shadow-md dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Token &amp; Cost</span>
            <Coins className="h-4 w-4 text-teal-700 dark:text-teal-400" />
          </div>
          <div className="mt-2.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold text-slate-900 dark:text-white">
              {summary
                ? (combinedTotal ?? summary.total_tokens).toLocaleString()
                : "—"}
            </span>
            <span className="text-xs text-slate-500">total tokens</span>
          </div>
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span className="font-mono">
              {summary?.estimated_cost_usd !== null && summary?.estimated_cost_usd !== undefined
                ? `$${summary.estimated_cost_usd.toFixed(5)}`
                : "Pricing unavailable"}{" "}
              · {summary?.llm_runs ?? 0} LLM runs
            </span>
            <span className="inline-flex items-center gap-0.5 font-semibold text-teal-700 group-hover:translate-x-0.5 transition dark:text-teal-400">
              Open <ArrowRight className="h-3 w-3" />
            </span>
          </div>
        </Link>

        <Link
          href="/analytics/performance"
          className="group rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm transition hover:border-teal-500 hover:shadow-md dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Performance</span>
            <Gauge className="h-4 w-4 text-teal-700 dark:text-teal-400" />
          </div>
          <div className="mt-2.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? `${Math.round(summary.latency_p50_ms)} ms` : "—"}
            </span>
            <span className="text-xs text-slate-500">p50 latency</span>
          </div>
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span className="font-mono">
              p95: {summary ? `${Math.round(summary.latency_p95_ms)} ms` : "—"} · Err:{" "}
              {fmtPct(summary?.error_rate)}
            </span>
            <span className="inline-flex items-center gap-0.5 font-semibold text-teal-700 group-hover:translate-x-0.5 transition dark:text-teal-400">
              Open <ArrowRight className="h-3 w-3" />
            </span>
          </div>
        </Link>

        <Link
          href="/analytics/rag"
          className="group rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm transition hover:border-teal-500 hover:shadow-md dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>RAG Pipeline</span>
            <DatabaseZap className="h-4 w-4 text-teal-700 dark:text-teal-400" />
          </div>
          <div className="mt-2.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold text-slate-900 dark:text-white">
              {summary?.avg_best_score !== null && summary?.avg_best_score !== undefined
                ? summary.avg_best_score.toFixed(3)
                : "—"}
            </span>
            <span className="text-xs text-slate-500">avg similarity</span>
          </div>
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span className="font-mono">
              {summary?.avg_kept_chunks ?? 0} chunks · Cache: {summary?.cache_hits ?? 0}
            </span>
            <span className="inline-flex items-center gap-0.5 font-semibold text-teal-700 group-hover:translate-x-0.5 transition dark:text-teal-400">
              Open <ArrowRight className="h-3 w-3" />
            </span>
          </div>
        </Link>

        <Link
          href="/analytics/safety"
          className="group rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm transition hover:border-teal-500 hover:shadow-md dark:border-slate-800 dark:bg-slate-900"
        >
          <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
            <span>Quality &amp; Safety</span>
            <ShieldCheck className="h-4 w-4 text-teal-700 dark:text-teal-400" />
          </div>
          <div className="mt-2.5 flex items-baseline gap-1.5">
            <span className="text-2xl font-bold text-slate-900 dark:text-white">
              {summary ? summary.guardrail_block_count : "—"}
            </span>
            <span className="text-xs text-slate-500">guardrail blocks</span>
          </div>
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span className="font-mono">
              👍 {fmtPct(summary?.thumbs_up_rate)} ({summary?.thumbs_count ?? 0})
            </span>
            <span className="inline-flex items-center gap-0.5 font-semibold text-teal-700 group-hover:translate-x-0.5 transition dark:text-teal-400">
              Open <ArrowRight className="h-3 w-3" />
            </span>
          </div>
        </Link>
      </section>

      {/* Clean 2-Column Overview Grid */}
      <section className="grid gap-6 lg:grid-cols-3">
        {/* Left (2 cols): Usage Per Model */}
        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm lg:col-span-2 dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between border-b border-slate-100 pb-3 dark:border-slate-800">
            <div>
              <h2 className="text-sm font-bold text-slate-900 dark:text-white">
                Usage Per Model (Retrieval vs. Generator)
              </h2>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Mirrors Google AI Studio &ldquo;Usage per model&rdquo; split across Brightwave RAG models.
              </p>
            </div>
            <Link
              href="/analytics/tokens"
              className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"
            >
              Token Math <ArrowRight className="h-3 w-3" />
            </Link>
          </div>

          <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                  <th className="py-2 pr-4">Model</th>
                  <th className="py-2 pr-4">RAG Step</th>
                  <th className="py-2 pr-4">Calls</th>
                  <th className="py-2 pr-4">Input</th>
                  <th className="py-2 pr-4">Output (Vis)</th>
                  <th className="py-2 pr-4">Reasoning</th>
                  <th className="py-2">Total</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
                {(!data?.model_breakdown || data.model_breakdown.length === 0) && (
                  <tr>
                    <td colSpan={7} className="py-6 text-center text-slate-500">
                      No model calls recorded in this window yet.
                    </td>
                  </tr>
                )}
                {data?.model_breakdown?.map((m) => (
                  <tr key={`${m.role}-${m.model}`}>
                    <td className="py-2.5 pr-4 font-mono font-semibold text-slate-800 dark:text-slate-100">
                      {m.model}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-600 dark:text-slate-300">{m.role}</td>
                    <td className="py-2.5 pr-4 font-mono">{m.calls}</td>
                    <td className="py-2.5 pr-4 font-mono">
                      {m.input_tokens !== null && m.input_tokens !== undefined
                        ? m.input_tokens.toLocaleString()
                        : "Unavailable"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{m.output_tokens.toLocaleString()}</td>
                    <td className="py-2.5 pr-4 font-mono text-amber-700 dark:text-amber-300">
                      {m.reasoning_tokens !== null && m.reasoning_tokens !== undefined
                        ? m.reasoning_tokens.toLocaleString()
                        : "Unavailable"}
                    </td>
                    <td className="py-2.5 font-mono font-semibold">
                      {m.total_tokens !== null && m.total_tokens !== undefined
                        ? m.total_tokens.toLocaleString()
                        : "Unavailable"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right (1 col): System Health & Admin Shortcut */}
        <div className="flex flex-col justify-between rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div>
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">
              System Health &amp; Governance
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Live operational counters across {summary?.total_runs ?? 0} root traces.
            </p>
            <dl className="mt-4 divide-y divide-slate-100 text-xs dark:divide-slate-800">
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-500 dark:text-slate-400">Total Requests</dt>
                <dd className="font-mono font-semibold">{summary?.total_runs ?? 0}</dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-500 dark:text-slate-400">Error Rate / Retries</dt>
                <dd className="font-mono font-semibold">
                  {fmtPct(summary?.error_rate)} / {summary?.llm_retries ?? 0} retries
                </dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-500 dark:text-slate-400">Daily Budget Policy</dt>
                <dd className="font-mono font-semibold">
                  {(data?.governance?.daily_token_quota ?? 15000).toLocaleString()} tok
                </dd>
              </div>
              <div className="flex items-center justify-between py-2">
                <dt className="text-slate-500 dark:text-slate-400">Quota Blocks</dt>
                <dd className="font-mono font-semibold">{summary?.quota_blocked_count ?? 0}</dd>
              </div>
            </dl>
          </div>
          <Link
            href="/analytics/users"
            className="mt-4 inline-flex items-center justify-center gap-1.5 rounded-xl border border-teal-200 bg-teal-50 px-3 py-2 text-xs font-semibold text-teal-800 transition hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300"
          >
            <span>Open Admin &amp; User Analytics</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
        </div>
      </section>

      {/* Clean Compact Recent Traces */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3 dark:border-slate-800">
          <div>
            <h2 className="text-sm font-bold text-slate-900 dark:text-white">
              Recent LangSmith Traces (Anonymized)
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Latest 10 production runs with PII scrubbed before tracing.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setChatOpen(true)}
            className="rounded-xl border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-800 transition hover:bg-teal-100 dark:border-teal-800 dark:bg-teal-950/50 dark:text-teal-300"
          >
            Test in Chat Widget →
          </button>
        </div>

        <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-4">Trace</th>
                <th className="py-2 pr-4">Time</th>
                <th className="py-2 pr-4">Latency</th>
                <th className="py-2 pr-4">Tokens (Ret + Prompt + Vis + Reas)</th>
                <th className="py-2 pr-4">Cache</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {(!data?.recent_runs || data.recent_runs.length === 0) && (
                <tr>
                  <td colSpan={6} className="py-6 text-center text-slate-500">
                    No traces recorded in this window yet.
                  </td>
                </tr>
              )}
              {data?.recent_runs.slice(0, 10).map((run) => {
                const tok = run.combined_total_tokens ?? run.total_tokens ?? null;
                return (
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
                        run.run_id.slice(0, 8)
                      )}
                    </td>
                    <td className="py-2.5 pr-4 text-slate-500 dark:text-slate-400">
                      {run.timestamp ? new Date(run.timestamp).toLocaleTimeString() : "—"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{Math.round(run.latency_ms)} ms</td>
                    <td className="py-2.5 pr-4 font-mono">
                      <span className="font-semibold">{tok}</span>
                      {tok !== null && tok > 0 && run.prompt_tokens !== undefined && (
                        <span className="ml-2 text-[11px] text-slate-400">
                          ({run.embedding_tokens ?? 0}ret + {run.prompt_tokens}p +{" "}
                          {run.output_tokens ?? 0}v + {run.reasoning_tokens ?? 0}r)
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
                    <td className="py-2.5">
                      {run.error ? (
                        <span className="font-semibold text-rose-600">Error</span>
                      ) : (
                        <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                          OK
                        </span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
