"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  ArrowLeft, ExternalLink, ChevronDown, Activity, Info,
} from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import type { RecentRun } from "@/types/analytics";

function fmtInt(value: number | null | undefined, fallback = "Unavailable") {
  return value === null || value === undefined ? fallback : value.toLocaleString();
}
function fmtUsd(value: number | null | undefined, digits = 6, fallback = "Unavailable") {
  return value === null || value === undefined ? fallback : `$${value.toFixed(digits)}`;
}
function Panel({ title, subtitle, children, className = "" }: {
  title: string; subtitle?: string; children: React.ReactNode; className?: string;
}) {
  return (
    <section className={`rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-5 ${className}`}>
      <div className="mb-4">
        <h3 className="text-sm font-semibold text-slate-900 dark:text-white">{title}</h3>
        {subtitle && <p className="mt-1 text-xs leading-5 text-slate-500 dark:text-slate-400">{subtitle}</p>}
      </div>
      {children}
    </section>
  );
}
function MetricCard({ label, value, helper, accent = "slate" }: {
  label: string; value: string; helper: string; accent?: "slate" | "teal" | "blue" | "amber";
}) {
  const accents = {
    slate: "border-slate-200 dark:border-slate-800",
    teal: "border-teal-200 dark:border-teal-900",
    blue: "border-blue-200 dark:border-blue-900",
    amber: "border-amber-200 dark:border-amber-900",
  };
  return (
    <div className={`min-w-0 rounded-2xl border bg-white p-4 dark:bg-slate-900 ${accents[accent]}`}>
      <p className="text-xs font-medium text-slate-500 dark:text-slate-400">{label}</p>
      <p className="mt-2 break-words font-mono text-2xl font-bold tracking-tight text-slate-950 dark:text-white">{value}</p>
      <p className="mt-1 text-[11px] leading-4 text-slate-500 dark:text-slate-400">{helper}</p>
    </div>
  );
}
function BarRow({ label, value, total, color, note }: {
  label: string; value: number | null; total: number; color: string; note?: string;
}) {
  const width = value === null || total <= 0 ? 0 : Math.min(100, (value / total) * 100);
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-3 text-xs">
        <span className="flex min-w-0 items-center gap-2 text-slate-700 dark:text-slate-200">
          <span className={`h-2.5 w-2.5 shrink-0 rounded-sm ${color}`} />
          <span>{label}</span>
          {note && <span className="hidden text-[10px] text-slate-400 sm:inline">{note}</span>}
        </span>
        <span className="shrink-0 font-mono font-semibold text-slate-900 dark:text-white">{fmtInt(value)}</span>
      </div>
      <div className="h-2.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${width}%` }} />
      </div>
    </div>
  );
}
function RecentUsageBars({ runs }: { runs: RecentRun[] }) {
  const rows = runs.slice(0, 8).slice().reverse();
  const max = Math.max(1, ...rows.map((r) => r.combined_total_tokens ?? r.total_tokens ?? 0));
  if (!rows.length) return <p className="py-8 text-center text-xs text-slate-500">No request history in this time window.</p>;
  return (
    <div className="flex h-44 items-end gap-2 border-b border-l border-slate-200 px-2 pb-2 dark:border-slate-700">
      {rows.map((run, index) => {
        const value = run.combined_total_tokens ?? run.total_tokens ?? 0;
        const height = Math.max(3, (value / max) * 100);
        return (
          <div key={run.run_id} className="group relative flex h-full min-w-0 flex-1 flex-col justify-end">
            <div className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-2 hidden -translate-x-1/2 whitespace-nowrap rounded-lg bg-slate-950 px-2 py-1 text-[10px] text-white shadow-lg group-hover:block">
              {value.toLocaleString()} tokens · {run.timestamp ? new Date(run.timestamp).toLocaleString() : `Request ${index + 1}`}
            </div>
            <div className="w-full rounded-t-md bg-teal-500/90 transition-colors group-hover:bg-teal-400" style={{ height: `${height}%` }} />
            <span className="mt-1 truncate text-center text-[9px] text-slate-400">{run.run_id.slice(0, 5)}</span>
          </div>
        );
      })}
    </div>
  );
}
function Diagnostics({ children }: { children: React.ReactNode }) {
  return (
    <details className="group rounded-2xl border border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <summary className="flex cursor-pointer list-none items-center justify-between gap-3 p-4 sm:p-5">
        <div className="flex items-center gap-3">
          <div className="rounded-xl bg-slate-100 p-2 text-slate-600 dark:bg-slate-800 dark:text-slate-300"><Activity className="h-4 w-4" /></div>
          <div><p className="text-sm font-semibold text-slate-900 dark:text-white">Advanced diagnostics</p><p className="mt-0.5 text-xs text-slate-500">Request accounting, reconciliation, pricing and raw metadata</p></div>
        </div>
        <ChevronDown className="h-4 w-4 text-slate-500 transition group-open:rotate-180" />
      </summary>
      <div className="space-y-5 border-t border-slate-100 p-4 dark:border-slate-800 sm:p-5">{children}</div>
    </details>
  );
}

export default function TokensAnalyticsPage() {
  const { data, loading, errorMsg, langsmithUrl, geminiUsageUrl } = useAnalytics();
  const [showAllRuns, setShowAllRuns] = useState(false);
  const [modelFilter, setModelFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const summary = data?.live_summary;
  const runs = data?.recent_runs ?? [];
  const models = data?.model_breakdown ?? [];
  const dailyUsage = data?.daily_usage ?? [];
  const userBreakdown = data?.user_breakdown ?? [];
  const budget = data?.budget;
  const hasBudgetLimit = budget?.daily_limit_usd != null || budget?.monthly_limit_usd != null;
  const todayHasRequests = (budget?.today_requests ?? 0) > 0;
  const dailyCostIncomplete = budget?.daily_limit_usd != null && todayHasRequests && !budget.today_cost_complete;
  const monthlyCostIncomplete = budget?.monthly_limit_usd != null && budget.month_to_date_cost_complete === false;
  const budgetDataIncomplete = dailyCostIncomplete || monthlyCostIncomplete;
  const overBudget = (budget?.daily_utilization ?? 0) >= 1
    || (budget?.month_to_date_utilization ?? 0) >= 1
    || (budget?.monthly_utilization ?? 0) >= 1;
  const budgetOutlook = !hasBudgetLimit
    ? { value: "Not configured", helper: "Set a daily or monthly spending limit to enable monitoring.", accent: "slate" as const }
    : budgetDataIncomplete
      ? { value: "Insufficient data", helper: "Usage exists, but cost telemetry is incomplete for a configured budget.", accent: "amber" as const }
      : overBudget
        ? { value: "Over budget", helper: "Recorded or projected spending has reached or exceeded a configured limit.", accent: "amber" as const }
        : budget?.warning
          ? { value: "Near limit", helper: "Spending has reached at least 80% of a configured limit.", accent: "amber" as const }
          : { value: "Within limit", helper: "Available cost data is below the configured budget thresholds.", accent: "teal" as const };

  if (loading && !summary) return <div className="rounded-2xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">Loading token and cost analytics…</div>;
  if (!summary) return <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 text-center text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">Token and cost telemetry is currently unavailable{errorMsg ? `: ${errorMsg}` : "."}</div>;

  const embedding = summary.embedding_tokens;
  const generator = summary.total_generator_tokens ?? summary.total_tokens;
  const prompt = summary.prompt_tokens;
  const visible = summary.output_tokens;
  const reasoning = summary.reasoning_tokens;
  const ragTotal = summary.total_rag_tokens ?? summary.combined_total_tokens ?? null;
  const queries = summary.total_user_queries ?? summary.total_runs;
  const embeddingCalls = summary.total_embedding_api_calls ?? summary.embedding_calls ?? 0;
  const generatorCalls = summary.total_generator_api_calls ?? summary.llm_calls ?? 0;
  const apiCalls = summary.total_api_calls ?? embeddingCalls + generatorCalls;
  const failed = summary.total_failed_requests ?? summary.error_count ?? 0;
  const successful = summary.total_successful_requests ?? Math.max(0, summary.total_runs - failed);
  const estimatedCost = summary.estimated_cost_usd;
  const paidEstimate = summary.paid_tier_estimated_cost_usd;
  const costIsIncomplete = summary.cost_status === "incomplete_metadata"
    || summary.cost_status === "partial_missing_reasoning";
  const costPerQuery = summary.cost_per_query_usd
    ?? (summary.cost_per_1k_queries_usd !== null && summary.cost_per_1k_queries_usd !== undefined
      ? summary.cost_per_1k_queries_usd / 1000 : null);
  const costPerSuccessfulQuery = summary.cost_per_successful_query_usd ?? null;
  const reasoningComplete = reasoning !== null && reasoning !== undefined && (summary.reasoning_missing_count ?? 0) === 0;
  const classified = reasoningComplete ? prompt + visible + reasoning : null;
  const unclassified = classified === null ? null : Math.max(0, generator - classified);
  const tokenMixTotal = classified ?? Math.max(0, prompt + visible);
  const reconciliation = summary.reconciliation;
  const reconciliationStatus = reconciliation?.status ?? "incomplete_metadata";
  const extraMetadata = summary.cached_content_tokens !== null && summary.cached_content_tokens !== undefined
    || summary.tool_use_prompt_tokens !== null && summary.tool_use_prompt_tokens !== undefined
    || Boolean(summary.input_tokens_by_modality && Object.keys(summary.input_tokens_by_modality).length)
    || Boolean(summary.output_tokens_by_modality && Object.keys(summary.output_tokens_by_modality).length);
  const pricing = Object.values(data?.pricing_catalog ?? {});
  const modelOptions = Array.from(new Set(runs.map((run) => run.model_used).filter((model): model is string => Boolean(model)))).sort();
  const filteredRuns = runs.filter((run) => {
    const matchesModel = modelFilter === "all" || run.model_used === modelFilter;
    const matchesStatus = statusFilter === "all" || (statusFilter === "failed" ? run.error : !run.error);
    return matchesModel && matchesStatus;
  });
  const visibleRuns = showAllRuns ? filteredRuns : filteredRuns.slice(0, 8);

  function exportUsageCsv() {
    const columns = ["request_id", "timestamp", "model", "prompt_tokens", "output_tokens", "embedding_tokens", "rag_total_tokens", "estimated_cost_usd", "cost_status", "pricing_tier", "latency_ms", "cache_status", "status"];
    const escapeCsv = (value: unknown) => {
      const raw = value === null || value === undefined ? "" : String(value);
      // Prevent spreadsheet formula injection when CSV cells are opened in Excel/Sheets.
      const safe = /^\s*[=+@-]/.test(raw) ? `'${raw}` : raw;
      return /[",\r\n]/.test(safe) ? `"${safe.replace(/"/g, '""')}"` : safe;
    };
    const rows = filteredRuns.map((run) => [
      run.request_id ?? run.run_id, run.timestamp, run.model_used ?? "", run.prompt_tokens,
      run.output_tokens, run.embedding_tokens, run.combined_total_tokens ?? run.total_tokens,
      run.estimated_cost_usd, run.cost_status ?? "", run.pricing_tier ?? "",
      run.latency_ms, run.cache_status ?? "", run.error ? "failed" : "success",
    ]);
    const csv = [columns, ...rows].map((row) => row.map(escapeCsv).join(",")).join("\r\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `token-cost-usage-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    URL.revokeObjectURL(url);
  }

  const costRows = models.filter((m) => m.estimated_cost_usd !== null && m.estimated_cost_usd !== undefined);
  const maxModelCost = Math.max(0, ...costRows.map((m) => m.estimated_cost_usd ?? 0));

  return (
    <div className="space-y-6">
      <header className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <Link href="/analytics" className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"><ArrowLeft className="h-3.5 w-3.5" />Back to Overview</Link>
          <h2 className="mt-2 text-2xl font-bold tracking-tight text-slate-950 dark:text-white">Token &amp; Cost</h2>
          <p className="mt-1 max-w-2xl text-sm text-slate-500 dark:text-slate-400">See what your chatbot consumes, where tokens go, and how AI usage translates into estimated cost.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          <a href={geminiUsageUrl} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950">Gemini AI Studio <ExternalLink className="h-3.5 w-3.5" /></a>
          <a href={langsmithUrl} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:border-teal-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">LangSmith <ExternalLink className="h-3.5 w-3.5" /></a>
        </div>
      </header>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Generator tokens" value={fmtInt(generator)} helper={`Across ${queries.toLocaleString()} user queries · Gemini reported total`} accent="teal" />
        <MetricCard label="Embedding tokens" value={fmtInt(embedding)} helper={summary.embedding_missing_count ? `${summary.embedding_missing_count} embedding call(s) lack token metadata` : `${embeddingCalls.toLocaleString()} embedding API calls`} accent="blue" />
        <MetricCard label="Estimated AI cost" value={costIsIncomplete ? "Incomplete" : fmtUsd(estimatedCost)} helper={costIsIncomplete ? "Usage metadata is incomplete; total cost is withheld rather than shown as $0." : summary.verified_billing_cost_usd == null ? "Estimate only · provider billing not connected" : `Verified billing: ${fmtUsd(summary.verified_billing_cost_usd)}`} accent={costIsIncomplete ? "amber" : "teal"} />
        <MetricCard label="Requests" value={queries.toLocaleString()} helper={`${successful} successful · ${failed} failed · ${apiCalls} API calls`} accent={failed ? "amber" : "slate"} />
      </section>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard label="Average cost / query" value={fmtUsd(costPerQuery, 8)} helper="Estimated total cost divided by all user queries" accent="teal" />
        <MetricCard label="Cost / successful query" value={fmtUsd(costPerSuccessfulQuery, 8)} helper="Includes recorded spend from failed attempts in the numerator" accent="blue" />
        <MetricCard label="P95 end-to-end latency" value={fmtInt(summary.latency_p95_ms)} helper="95% of recorded requests completed within this time (ms)" />
        <MetricCard label="P99 end-to-end latency" value={fmtInt(summary.latency_p99_ms)} helper="99% of recorded requests completed within this time (ms)" />
      </section>

      <Panel title="Daily token & cost trends" subtitle="Daily input/output tokens and estimated embedding/generator spend. Values reflect available telemetry only.">
        {dailyUsage.length === 0 ? <p className="py-6 text-center text-xs text-slate-500">No timestamped daily usage records are available.</p> : <div className="space-y-4">
          {dailyUsage.map((day) => {
            const maxTokens = Math.max(1, ...dailyUsage.map((d) => d.input_tokens + d.output_tokens));
            const maxCost = Math.max(0.000001, ...dailyUsage.map((d) => d.embedding_cost_usd + d.generator_cost_usd));
            return <div key={day.date} className="grid gap-2 sm:grid-cols-[90px_1fr_150px] sm:items-center">
              <span className="text-xs text-slate-500">{day.date}</span>
              <div className="space-y-2">
                <div className="flex h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full bg-blue-500" style={{width: `${day.input_tokens / maxTokens * 100}%`}}/><div className="h-full bg-teal-500" style={{width: `${day.output_tokens / maxTokens * 100}%`}}/></div>
                <div className="flex h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full bg-violet-500" style={{width: `${day.embedding_cost_usd / maxCost * 100}%`}}/><div className="h-full bg-amber-500" style={{width: `${day.generator_cost_usd / maxCost * 100}%`}}/></div>
              </div>
              <div className="text-right text-[11px]"><p className="font-mono font-semibold">{fmtInt(day.total_rag_tokens)} tokens</p><p className="text-slate-500">{day.cost_complete ? fmtUsd(day.estimated_cost_usd) : "Cost incomplete"}</p></div>
            </div>;
          })}
          <div className="flex flex-wrap gap-4 border-t border-slate-100 pt-3 text-[11px] text-slate-500 dark:border-slate-800"><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-blue-500"/>Input</span><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-teal-500"/>Output</span><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-violet-500"/>Embedding cost</span><span><i className="mr-1 inline-block h-2 w-2 rounded-sm bg-amber-500"/>Generator cost</span></div>
        </div>}
      </Panel>

      <Panel title="Budget & monthly forecast" subtitle="Limits are configured server-side with DAILY_COST_BUDGET_USD and MONTHLY_COST_BUDGET_USD.">
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          <MetricCard label="Today's requests" value={fmtInt(budget?.today_requests ?? 0)} helper={budget?.today_requests ? "Requests recorded today" : "No requests recorded today"} accent="blue" />
          <MetricCard label="Today's estimated spend" value={fmtUsd(budget?.today_spend_usd)} helper={budget?.today_requests === 0 ? "No usage recorded today" : budget?.daily_utilization == null ? (budget?.today_cost_complete ? "Daily limit not configured" : "Daily cost telemetry incomplete") : `${(budget.daily_utilization * 100).toFixed(1)}% of daily limit`} />
          <MetricCard label="Daily budget" value={fmtUsd(budget?.daily_limit_usd)} helper="Configured daily spending limit" />
          <MetricCard label="Month-to-date spend" value={fmtUsd(budget?.month_to_date_spend_usd)} helper={budget?.month_to_date_utilization == null ? "Incomplete month data or limit not set" : `${(budget.month_to_date_utilization * 100).toFixed(1)}% of monthly limit`} />
          <MetricCard label="Projected monthly spend" value={fmtUsd(budget?.projected_monthly_usd)} helper={`${budget?.projection_basis_days ?? 0} complete day(s) used for average`} />
          <MetricCard label="Monthly budget" value={fmtUsd(budget?.monthly_limit_usd)} helper={budget?.monthly_utilization == null ? "Monthly limit not configured" : `${(budget.monthly_utilization * 100).toFixed(1)}% projected utilization`} />
          <MetricCard label="Budget outlook" value={budgetOutlook.value} helper={budgetOutlook.helper} accent={budgetOutlook.accent} />
        </div>
        {budget?.warning && <p className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">Budget warning: daily spend, month-to-date spend, or projected monthly spend has reached at least 80% of its configured limit.</p>}
        {!hasBudgetLimit && <p className="mt-3 text-xs text-slate-500">Budget monitoring is inactive until DAILY_COST_BUDGET_USD or MONTHLY_COST_BUDGET_USD is configured in the backend deployment.</p>}
        {budgetDataIncomplete && <p className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">Budget status is withheld because one or more configured periods have incomplete cost telemetry. A recorded Free Tier cost of $0 remains a valid cost when telemetry is marked complete.</p>}
      </Panel>
      <Panel title="Period-over-period cost comparison" subtitle="Compares the first and second halves of the selected analytics window using complete-cost days only.">
        <div className="grid gap-3 sm:grid-cols-3">
          <MetricCard label="Current period" value={fmtUsd(budget?.period_comparison.current_period_cost_usd)} helper={`${budget?.period_comparison.current_days ?? 0} complete day(s)`} />
          <MetricCard label="Previous period" value={fmtUsd(budget?.period_comparison.previous_period_cost_usd)} helper={`${budget?.period_comparison.previous_days ?? 0} complete day(s)`} />
          <MetricCard label="Change" value={budget?.period_comparison.change_percent == null ? "Unavailable" : `${budget.period_comparison.change_percent > 0 ? "+" : ""}${budget.period_comparison.change_percent.toFixed(1)}%`} helper="Current vs previous period" accent={budget?.period_comparison.change_percent != null && budget.period_comparison.change_percent > 0 ? "amber" : "teal"} />
        </div>
      </Panel>

      <Panel title="Usage by user" subtitle="Anonymized user identifiers only. Ranking is based on recorded requests; no personal identity is exposed.">
        {userBreakdown.length === 0 ? <p className="py-6 text-center text-xs text-slate-500">No user-level telemetry is available.</p> : <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="overflow-x-auto"><table className="w-full min-w-[600px] text-left text-xs"><thead><tr className="border-b border-slate-200 text-[10px] uppercase text-slate-500 dark:border-slate-700"><th className="py-2">User hash</th><th>Queries</th><th>RAG tokens</th><th>Estimated cost</th><th>Avg cost / query</th></tr></thead><tbody>{userBreakdown.map((u)=><tr key={u.user_hash} className="border-b border-slate-100 dark:border-slate-800"><td className="py-3 font-mono">{(u.user_hash ?? "anonymous").slice(0,12)}</td><td>{fmtInt(u.total_user_queries ?? u.total_runs)}</td><td>{fmtInt(u.total_rag_tokens ?? u.combined_total_tokens)}</td><td className="font-mono">{fmtUsd(u.estimated_cost_usd)}</td><td className="font-mono">{u.total_user_queries ? fmtUsd((u.estimated_cost_usd ?? 0)/u.total_user_queries) : "—"}</td></tr>)}</tbody></table></div>}
      </Panel>

      <section className="grid gap-4 xl:grid-cols-[1.15fr_0.85fr]">
        <Panel title="Where are tokens being used?" subtitle="Generator token composition. Retrieval embeddings are shown separately because they belong to a different API call.">
          <div className="space-y-4">
            <BarRow label="Input / prompt" value={prompt} total={tokenMixTotal} color="bg-blue-500" />
            <BarRow label="Visible answer" value={visible} total={tokenMixTotal} color="bg-teal-500" />
            <BarRow label="Reasoning" value={reasoningComplete ? reasoning : null} total={tokenMixTotal} color="bg-violet-500" note={reasoningComplete ? undefined : "Metadata incomplete"} />
            {unclassified !== null && unclassified > 0 && <BarRow label="Unclassified / other" value={unclassified} total={generator} color="bg-amber-400" note="Included in Gemini total" />}
            <div className="rounded-xl bg-slate-50 p-3 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
              <div className="flex flex-wrap justify-between gap-2"><span>Generator total</span><strong className="font-mono">{generator.toLocaleString()}</strong></div>
              <div className="mt-1 flex flex-wrap justify-between gap-2"><span>Retrieval / embedding</span><strong className="font-mono">{fmtInt(embedding)}</strong></div>
              <div className="mt-1 flex flex-wrap justify-between gap-2"><span>Combined RAG total</span><strong className="font-mono">{fmtInt(ragTotal, "Incomplete")}</strong></div>
            </div>
            {classified === null && <p className="text-[11px] leading-5 text-amber-700 dark:text-amber-300">The reasoning breakdown is incomplete for this time window. The chart does not infer missing token categories.</p>}
          </div>
        </Panel>
        <Panel title="Recent query consumption" subtitle="Latest recorded requests in the selected time window. Hover over a bar to inspect its token count.">
          <RecentUsageBars runs={runs} />
          <p className="mt-2 text-[11px] text-slate-400">This is a recent-request comparison, not a full time-series aggregation.</p>
        </Panel>
      </section>

      <section className="grid gap-4 xl:grid-cols-[0.9fr_1.1fr]">
        <Panel title="Estimated cost composition" subtitle={`Current pricing tier: ${summary.pricing_tier ?? "not specified"}. Estimates are not provider invoices.`}>
          <div className="space-y-3">
            {[
              { label: "Embedding", value: summary.embedding_cost_usd, color: "bg-blue-500" },
              { label: "Generator input", value: summary.generator_input_cost_usd, color: "bg-teal-500" },
              { label: "Generator output", value: summary.generator_output_cost_usd, color: "bg-violet-500" },
            ].map((row) => {
              const amount = row.value ?? 0;
              const ratio = estimatedCost && estimatedCost > 0 ? amount / estimatedCost * 100 : 0;
              return <div key={row.label} className="space-y-1.5"><div className="flex justify-between gap-3 text-xs"><span className="text-slate-600 dark:text-slate-300">{row.label}</span><strong className="font-mono text-slate-900 dark:text-white">{fmtUsd(row.value)}</strong></div><div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className={`h-full rounded-full ${row.color}`} style={{ width: `${Math.min(100, Math.max(0, ratio))}%` }} /></div></div>;
            })}
            <div className="border-t border-slate-100 pt-3 dark:border-slate-800">
              <div className="flex justify-between gap-3 text-sm"><span className="font-semibold text-slate-800 dark:text-slate-100">Total estimated cost</span><strong className="font-mono text-slate-950 dark:text-white">{fmtUsd(estimatedCost)}</strong></div>
              <p className="mt-1 text-[11px] text-slate-500">{costPerQuery === null ? "Cost per query unavailable" : `${fmtUsd(costPerQuery, 8)} estimated per query`}</p>
              <p className="mt-1 text-[11px] text-slate-500">{costPerSuccessfulQuery === null ? "Cost per successful query unavailable" : `${fmtUsd(costPerSuccessfulQuery, 8)} estimated per successful query`}</p>
            </div>
            {!costIsIncomplete && paidEstimate !== null && paidEstimate !== undefined && <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 dark:border-amber-900 dark:bg-amber-950/20"><p className="text-xs font-semibold text-amber-900 dark:text-amber-200">Standard paid-tier comparison</p><p className="mt-1 font-mono text-lg font-bold text-amber-950 dark:text-amber-100">{fmtUsd(paidEstimate)}</p><p className="text-[11px] text-amber-800 dark:text-amber-300">Hypothetical estimate using paid pricing; not actual Free Tier expenditure.</p></div>}
            <p className="text-[11px] text-slate-500">Verified provider billing: {fmtUsd(summary.verified_billing_cost_usd)}.</p>
          </div>
        </Panel>
        <Panel title="Cost by model" subtitle="Compare estimated cost across the embedding and generator models used in this window.">
          {models.length === 0 ? <p className="py-8 text-center text-xs text-slate-500">No model usage recorded for this period.</p> : <div className="space-y-4">{models.map((model) => {
            const amount = model.estimated_cost_usd;
            const width = amount == null || maxModelCost <= 0 ? 0 : amount / maxModelCost * 100;
            return <div key={`${model.role}-${model.model}`} className="space-y-1.5"><div className="flex flex-wrap items-center justify-between gap-2 text-xs"><div><p className="font-semibold text-slate-800 dark:text-slate-100">{model.model}</p><p className="text-[10px] text-slate-500">{model.role} · {model.calls} calls · {model.pricing_tier ?? "tier unknown"}</p></div><strong className="font-mono">{model.pricing_available === false ? "Pricing unavailable" : fmtUsd(amount)}</strong></div><div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-teal-500" style={{ width: `${width}%` }} /></div></div>;
          })}</div>}
        </Panel>
      </section>

      <div className="flex flex-col gap-3 rounded-2xl border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex flex-wrap gap-2">
          <label className="text-[11px] font-medium text-slate-500">Model
            <select value={modelFilter} onChange={(event) => { setModelFilter(event.target.value); setShowAllRuns(false); }} className="mt-1 block min-w-40 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100">
              <option value="all">All models</option>{modelOptions.map((model) => <option key={model} value={model}>{model}</option>)}
            </select>
          </label>
          <label className="text-[11px] font-medium text-slate-500">Request status
            <select value={statusFilter} onChange={(event) => { setStatusFilter(event.target.value); setShowAllRuns(false); }} className="mt-1 block min-w-36 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100">
              <option value="all">All statuses</option><option value="success">Successful</option><option value="failed">Failed</option>
            </select>
          </label>
        </div>
        <div className="flex items-center gap-3">
          <p className="text-[11px] text-slate-500">{filteredRuns.length} of {runs.length} requests</p>
          <button type="button" onClick={exportUsageCsv} disabled={filteredRuns.length === 0} className="rounded-xl bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:cursor-not-allowed disabled:opacity-40 dark:bg-teal-500 dark:text-slate-950">Export CSV</button>
        </div>
      </div>

      <Panel title="Recent API activity" subtitle="Filter requests by model or outcome, then export the matching rows. Missing usage and cost remain blank in the CSV rather than being reported as zero.">
        <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[1300px] text-left text-xs">
            <thead><tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500 dark:border-slate-700">{["Request","Time","Model","Input","Output","Embedding","RAG total","Est. cost","Pricing tier","Cost status","Latency","Cache","Status"].map((h) => <th key={h} className="px-3 py-3 font-semibold">{h}</th>)}</tr></thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {visibleRuns.length === 0 ? <tr><td colSpan={13} className="py-8 text-center text-slate-500">No requests in this time window.</td></tr> : visibleRuns.map((run) => {
                const tokenCount = run.combined_total_tokens ?? run.total_tokens;
                return <tr key={run.run_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="px-3 py-3 font-mono">{run.run_url ? <a href={run.run_url} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1 text-teal-700 hover:underline dark:text-teal-400">{(run.request_id ?? run.run_id).slice(0, 9)} <ExternalLink className="h-3 w-3" /></a> : (run.request_id ?? run.run_id).slice(0, 9)}</td>
                  <td className="whitespace-nowrap px-3 py-3 text-slate-500">{run.timestamp ? new Date(run.timestamp).toLocaleString() : "—"}</td>
                  <td className="px-3 py-3 font-mono">{run.model_used ?? "—"}</td>
                  <td className="px-3 py-3 font-mono">{fmtInt(run.prompt_tokens)}</td>
                  <td className="px-3 py-3 font-mono">{fmtInt(run.output_tokens)}</td>
                  <td className="px-3 py-3 font-mono">{fmtInt(run.embedding_tokens)}</td>
                  <td className="px-3 py-3 font-mono font-semibold">{tokenCount !== null && tokenCount !== undefined && tokenCount > 0 ? tokenCount.toLocaleString() : "Unavailable"}</td>
                  <td className="px-3 py-3 font-mono">{fmtUsd(run.estimated_cost_usd)}</td>
                  <td className="px-3 py-3">{run.pricing_tier ?? "—"}</td>
                  <td className="px-3 py-3">{run.cost_status ?? "Unavailable"}</td>
                  <td className="px-3 py-3 font-mono">{Math.round(run.latency_ms).toLocaleString()} ms</td>
                  <td className="px-3 py-3">{run.cache_status ?? "—"}</td>
                  <td className="px-3 py-3"><span className={`rounded-full px-2 py-1 text-[10px] font-semibold ${run.error ? "bg-rose-50 text-rose-700 dark:bg-rose-950/40 dark:text-rose-300" : "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300"}`}>{run.error ? "Failed" : "Success"}</span></td>
                </tr>;
              })}
            </tbody>
          </table>
        </div>
        {filteredRuns.length > 8 && <button type="button" onClick={() => setShowAllRuns((v) => !v)} className="mt-3 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400">{showAllRuns ? "Show fewer requests" : `Show all ${filteredRuns.length} requests`}</button>}
      </Panel>

      <Diagnostics>
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
            <div className="flex items-center justify-between gap-2"><h4 className="text-xs font-bold uppercase tracking-wide text-slate-700 dark:text-slate-200">Generator token reconciliation</h4><span className={`rounded-full px-2 py-1 text-[10px] font-semibold ${reconciliationStatus === "matched" ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300" : reconciliationStatus === "mismatched" ? "bg-rose-50 text-rose-700 dark:bg-rose-950/40 dark:text-rose-300" : "bg-amber-50 text-amber-700 dark:bg-amber-950/40 dark:text-amber-300"}`}>{reconciliationStatus.replaceAll("_", " ")}</span></div>
            <dl className="mt-3 space-y-2 text-xs">{[["Gemini reported total", reconciliation?.api_reported_total],["Locally calculated total",reconciliation?.locally_calculated_total],["Difference",reconciliation?.difference]].map(([label,value]) => <div key={String(label)} className="flex justify-between gap-3"><dt className="text-slate-500">{label}</dt><dd className="font-mono font-semibold">{fmtInt(value == null ? null : Number(value))}</dd></div>)}</dl>
            <p className="mt-3 text-[11px] leading-5 text-slate-500">Embedding tokens are excluded. Missing component metadata remains incomplete rather than being inferred.</p>
            {reconciliation?.requests && reconciliation.requests.length > 0 && <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-[11px]"><thead><tr className="text-slate-500"><th className="py-2">Request</th><th>API total</th><th>Local</th><th>Status</th></tr></thead><tbody>{reconciliation.requests.map((row) => <tr key={row.request_id} className="border-t border-slate-100 dark:border-slate-800"><td className="py-2 font-mono">{row.request_id.slice(0,8)}</td><td>{fmtInt(row.api_reported_total)}</td><td>{fmtInt(row.locally_calculated_total)}</td><td>{row.status.replaceAll("_"," ")}</td></tr>)}</tbody></table></div>}
          </div>
          <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
            <h4 className="text-xs font-bold uppercase tracking-wide text-slate-700 dark:text-slate-200">Request accounting</h4>
            <dl className="mt-3 grid grid-cols-2 gap-3 text-xs">{[["User queries",queries],["Conversations",summary.total_conversations],["Embedding calls",embeddingCalls],["Generator calls",generatorCalls],["Total API calls",apiCalls],["Retries",summary.llm_retries],["Successful",successful],["Failed",failed]].map(([label,value]) => <div key={String(label)}><dt className="text-slate-500">{label}</dt><dd className="mt-1 font-mono font-semibold">{fmtInt(value as number | null)}</dd></div>)}</dl>
          </div>
        </div>

        {extraMetadata && <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800"><h4 className="text-xs font-bold text-slate-800 dark:text-slate-100">Additional Gemini usage metadata</h4><div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">{summary.cached_content_tokens != null && <div><p className="text-slate-500">Cached content tokens</p><p className="mt-1 font-mono font-semibold">{fmtInt(summary.cached_content_tokens)}</p></div>}{summary.tool_use_prompt_tokens != null && <div><p className="text-slate-500">Tool-use prompt tokens</p><p className="mt-1 font-mono font-semibold">{fmtInt(summary.tool_use_prompt_tokens)}</p></div>}{summary.input_tokens_by_modality && <div><p className="text-slate-500">Input by modality</p><p className="mt-1 font-mono">{Object.entries(summary.input_tokens_by_modality).map(([k,v]) => `${k}: ${v}`).join(" · ")}</p></div>}{summary.output_tokens_by_modality && <div><p className="text-slate-500">Output by modality</p><p className="mt-1 font-mono">{Object.entries(summary.output_tokens_by_modality).map(([k,v]) => `${k}: ${v}`).join(" · ")}</p></div>}</div></div>}

        <div className="rounded-xl border border-slate-200 p-4 dark:border-slate-800">
          <h4 className="text-xs font-bold text-slate-800 dark:text-slate-100">Model pricing catalog</h4>
          <div className="mobile-table-scroll-hint sm:hidden" aria-label="Table can be scrolled horizontally"><span aria-hidden="true">↔</span><span>Swipe left or right to view all columns</span></div>
        <div className="mt-3 overflow-x-auto"><table className="w-full min-w-[700px] text-left text-xs"><thead><tr className="border-b border-slate-200 text-[10px] uppercase text-slate-500 dark:border-slate-700">{["Model","Role / Tier","Input / 1M","Output / 1M","Cached / 1M","Effective date"].map((h)=><th key={h} className="py-2 pr-3">{h}</th>)}</tr></thead><tbody>{pricing.map((p)=><tr key={`${p.model_name}-${p.pricing_tier}`} className="border-b border-slate-100 dark:border-slate-800"><td className="py-2 pr-3 font-mono">{p.model_name}</td><td className="py-2 pr-3">{p.model_role} · {p.pricing_tier}</td><td className="py-2 pr-3 font-mono">{p.input_price_per_1m == null ? "—" : fmtUsd(p.input_price_per_1m,4)}</td><td className="py-2 pr-3 font-mono">{p.output_price_per_1m == null ? "—" : fmtUsd(p.output_price_per_1m,4)}</td><td className="py-2 pr-3 font-mono">{p.cached_input_price_per_1m == null ? "—" : fmtUsd(p.cached_input_price_per_1m,4)}</td><td className="py-2 pr-3">{p.effective_date}</td></tr>)}</tbody></table></div>
        </div>
      </Diagnostics>

      <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 text-[11px] leading-5 text-slate-600 dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" />
        Charts summarize only records returned by the selected analytics window. Missing token metadata, incomplete historical totals and unavailable provider billing are intentionally shown as unavailable; no values are estimated by the UI.
      </div>
    </div>
  );
}
