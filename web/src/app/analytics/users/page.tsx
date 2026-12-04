"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, CheckCircle2 } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { pctDelta } from "@/types/analytics";
import { AdminUserControls } from "@/components/AdminUserControls";

export default function UsersAndBenchmarksPage() {
  const { data } = useAnalytics();

  const savedBaseline = data?.benchmarks.baseline;
  const savedAdvanced = data?.benchmarks.advanced;
  const expBaseline = data?.experiments["v1-baseline"];
  const expAdvanced = data?.experiments["v2-advanced"];

  const beforeTokens = savedBaseline?.avg_tokens_per_query ?? expBaseline?.avg_tokens_per_query;
  const afterTokens = savedAdvanced?.avg_tokens_per_query ?? expAdvanced?.avg_tokens_per_query;
  const beforeCost = savedBaseline?.est_cost_per_1k_usd ?? expBaseline?.cost_per_1k_queries_usd;
  const afterCost = savedAdvanced?.est_cost_per_1k_usd ?? expAdvanced?.cost_per_1k_queries_usd;
  const beforeP95 = savedBaseline?.latency_p95_ms ?? expBaseline?.latency_p95_ms;
  const afterP95 = savedAdvanced?.latency_p95_ms ?? expAdvanced?.latency_p95_ms;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link
            href="/analytics"
            className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            <span>Back to Overview</span>
          </Link>
          <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">
            Admin &amp; User Analytics
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Per-user anonymized consumption, spending limits, daily quotas, and Before/After optimization benchmarks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-600 dark:text-slate-300">
          <span className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 dark:border-slate-700 dark:bg-slate-800">
            Quota: {(data?.governance?.daily_token_quota ?? 15000).toLocaleString()} tok/day
          </span>
          <span className="rounded-lg border border-slate-200 bg-white px-2.5 py-1 dark:border-slate-700 dark:bg-slate-800">
            Rate: {data?.governance?.rate_limit_per_minute ?? 20} req/min
          </span>
        </div>
      </div>

      {/* Clean 7-Column Per-User Table */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
            Per-User Consumption, Latency &amp; Quotas (Anonymized IDs)
          </h3>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            Rates: ${data?.pricing_per_1m_usd.input ?? 0.15}/1M in · $
            {data?.pricing_per_1m_usd.output ?? 0.6}/1M out
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[11px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-4">User Hash</th>
                <th className="py-2 pr-4">Requests</th>
                <th className="py-2 pr-4">p50 / p95</th>
                <th className="py-2 pr-4">Retrieval Tok</th>
                <th className="py-2 pr-4">Generator (Prompt+Vis+Reas)</th>
                <th className="py-2 pr-4">Est. Cost</th>
                <th className="py-2">Quota Blocks</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70">
              {(!data?.user_breakdown || data.user_breakdown.length === 0) && (
                <tr>
                  <td colSpan={7} className="py-6 text-center text-slate-500">
                    No user activity recorded in this window yet.
                  </td>
                </tr>
              )}
              {data?.user_breakdown?.map((u) => {
                const uEmb = u.embedding_tokens;
                const uReas = u.reasoning_tokens;
                return (
                  <tr key={u.user_hash}>
                    <td className="py-2.5 pr-4 font-mono text-[11px] font-semibold text-slate-700 dark:text-slate-200">
                      {u.user_hash}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">{u.total_runs}</td>
                    <td className="py-2.5 pr-4 font-mono">
                      {Math.round(u.latency_p50_ms)} / {Math.round(u.latency_p95_ms)} ms
                    </td>
                    <td className="py-2.5 pr-4 font-mono">
                      {uEmb !== null && uEmb !== undefined ? uEmb.toLocaleString() : "Unavailable"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">
                      <span className="font-semibold">{u.total_tokens.toLocaleString()}</span>
                      {u.total_tokens > 0 && (
                        <span className="ml-1.5 text-[11px] text-slate-400">
                          ({u.prompt_tokens}+{u.output_tokens}+{uReas ?? "?"})
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 pr-4 font-mono">
                      {u.estimated_cost_usd !== null && u.estimated_cost_usd !== undefined
                        ? `$${u.estimated_cost_usd.toFixed(5)}`
                        : "Unavailable"}
                    </td>
                    <td className="py-2.5 font-mono">{u.quota_blocked_count}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <AdminUserControls />

      {/* Before vs After Benchmark Comparison */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3 dark:border-slate-800">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">
              Before vs. After Optimization (<code className="font-mono text-xs">v1-baseline</code> vs{" "}
              <code className="font-mono text-xs">v2-advanced</code>)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Controlled golden dataset A/B snapshot results.
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-2.5 py-1 font-mono text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
            {savedBaseline ? "Baseline captured" : "Awaiting Run 1"} ·{" "}
            {savedAdvanced ? "Optimized captured" : "Awaiting Run 2"}
          </span>
        </div>

        <div className="mt-4 grid gap-4 md:grid-cols-3">
          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Avg Tokens / Query
            </p>
            <div className="mt-2 flex items-baseline justify-between font-mono">
              <span className="text-lg font-bold text-slate-900 dark:text-white">
                {beforeTokens ?? "—"} → <strong>{afterTokens ?? "—"}</strong>
              </span>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
                {beforeTokens && afterTokens ? pctDelta(beforeTokens, afterTokens) : "Pending"}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
              Est. Cost / 1,000 Queries
            </p>
            <div className="mt-2 flex items-baseline justify-between font-mono">
              <span className="text-lg font-bold text-slate-900 dark:text-white">
                {beforeCost !== undefined && beforeCost !== null ? `$${beforeCost.toFixed(3)}` : "—"} →{" "}
                <strong>{afterCost !== undefined && afterCost !== null ? `$${afterCost.toFixed(3)}` : "—"}</strong>
              </span>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
                {beforeCost && afterCost ? pctDelta(beforeCost, afterCost) : "Pending"}
              </span>
            </div>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-800/50">
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
              p95 Latency (ms)
            </p>
            <div className="mt-2 flex items-baseline justify-between font-mono">
              <span className="text-lg font-bold text-slate-900 dark:text-white">
                {beforeP95 ? `${Math.round(beforeP95)} ms` : "—"} →{" "}
                <strong>{afterP95 ? `${Math.round(afterP95)} ms` : "—"}</strong>
              </span>
              <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300">
                {beforeP95 && afterP95 ? pctDelta(beforeP95, afterP95) : "Pending"}
              </span>
            </div>
          </div>
        </div>

        {(savedBaseline?.deepeval || savedAdvanced?.deepeval) && (
          <div className="mt-4 flex flex-wrap items-center gap-4 rounded-xl border border-emerald-200 bg-emerald-50/60 px-4 py-3 text-xs text-emerald-900 dark:border-emerald-900/50 dark:bg-emerald-950/30 dark:text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span className="font-medium">
              DeepEval RAG Scores — Baseline:{" "}
              {JSON.stringify(savedBaseline?.deepeval ?? {})} | Optimized:{" "}
              {JSON.stringify(savedAdvanced?.deepeval ?? {})}
            </span>
          </div>
        )}
      </section>
    </div>
  );
}
