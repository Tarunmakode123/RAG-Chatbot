"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { Activity, ArrowLeft, Download, ExternalLink, Gauge, Search, ShieldCheck, Timer, Zap } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

function fmtMs(value: number | null | undefined): string {
  return value === null || value === undefined || !Number.isFinite(value) ? "Unavailable" : `${Math.round(value).toLocaleString()} ms`;
}
function fmtNumber(value: number | null | undefined, digits = 1): string {
  return value === null || value === undefined || !Number.isFinite(value) ? "Unavailable" : value.toLocaleString(undefined, { maximumFractionDigits: digits });
}
function Panel({ title, subtitle, children }: { title: string; subtitle?: string; children: React.ReactNode }) {
  return <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-5">
    <div className="mb-4"><h3 className="text-sm font-bold text-slate-900 dark:text-white">{title}</h3>{subtitle && <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>}</div>{children}
  </section>;
}
function Kpi({ label, value, helper, icon: Icon }: { label: string; value: string; helper: string; icon: React.ElementType }) {
  return <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
    <div className="flex items-center justify-between"><span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</span><Icon className="h-4 w-4 text-teal-600 dark:text-teal-400"/></div>
    <p className="mt-2 font-mono text-2xl font-bold text-slate-900 dark:text-white">{value}</p>
    <p className="mt-1 text-[10px] text-slate-500 dark:text-slate-400">{helper}</p>
  </div>;
}

export default function PerformanceAnalyticsPage() {
  const { data, hours, langsmithUrl, loading, errorMsg, fetchMetrics } = useAnalytics();
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const summary = data?.live_summary;
  const dist = data?.latency_distribution;
  const daily = data?.daily_performance ?? [];
  const runs = data?.recent_runs ?? [];
  const stage = summary?.stage_latency_summary ?? {};
  const stageLabels: Record<string, string> = {
    input_guardrail: "Input guardrails",
    retrieval_pipeline: "Retrieval pipeline",
    context_processing: "Context processing",
    llm_generation: "LLM generation",
    output_guardrail: "Output guardrails",
    response_finalization: "Response finalization",
  };
  const filteredRuns = useMemo(() => runs.filter((run) => {
    const matchesStatus = statusFilter === "all" || (statusFilter === "failed" ? run.error : !run.error);
    const q = query.trim().toLowerCase();
    const matchesQuery = !q || [run.request_id, run.run_id, run.model_used, run.cache_status, run.error_type]
      .some((v) => String(v ?? "").toLowerCase().includes(q));
    return matchesStatus && matchesQuery;
  }), [runs, statusFilter, query]);

  function exportCsv() {
    const headers = ["timestamp","request_id","latency_ms","status","model","cache_status","retry_count","embedding_latency_ms","vector_search_latency_ms","generation_duration_ms","model_ttft_ms","inter_chunk_avg_ms","error_type"];
    const rows = filteredRuns.map((r) => [r.timestamp,r.request_id ?? r.run_id,r.latency_ms,r.error ? "failed" : "success",r.model_used,r.cache_status,r.retry_count,r.embedding_latency_ms,r.vector_search_latency_ms,r.generation_duration_ms,r.model_ttft_ms,r.inter_chunk_avg_ms,r.error_type]);
    const csv = [headers, ...rows].map((row) => row.map((v) => `"${String(v ?? "").replaceAll('"','""')}"`).join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const a = document.createElement("a"); a.href = url; a.download = "performance-requests.csv"; a.click(); URL.revokeObjectURL(url);
  }

  const total = summary?.total_runs ?? 0;
  const success = summary?.success_rate;
  const retryRate = summary?.retry_rate;
  const maxDaily = Math.max(1, ...daily.map((d) => d.requests));
  const maxLatency = Math.max(1, ...daily.map((d) => d.avg_latency_ms ?? 0));
  const errorCategories = Object.entries(summary?.error_categories ?? {}).sort((a,b) => b[1]-a[1]);
  const stageEntries = Object.entries(stage);

  return <div className="space-y-6">
    <div className="flex flex-wrap items-start justify-between gap-3">
      <div>
        <Link href="/analytics" className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"><ArrowLeft className="h-3.5 w-3.5"/>Back to Overview</Link>
        <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">Performance Monitor</h2>
        <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Latency, pipeline timing, throughput, streaming signals, cache and reliability across the selected {hours}-hour window.</p>
      </div>
      <div className="flex flex-wrap gap-2">
        <button onClick={() => void fetchMetrics(true)} className="rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 dark:border-slate-700 dark:text-slate-200 dark:hover:bg-slate-800">{loading ? "Refreshing…" : "Refresh metrics"}</button>
        <a href={langsmithUrl} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950">Open LangSmith <ExternalLink className="h-3.5 w-3.5"/></a>
      </div>
    </div>
    {errorMsg && <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">Telemetry refresh issue: {errorMsg}</div>}
    {!summary ? <div className="rounded-xl border border-slate-200 p-8 text-center text-sm text-slate-500 dark:border-slate-800">Performance telemetry is unavailable for this window.</div> : <>
      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi label="Average latency" value={fmtMs(summary.avg_latency_ms)} helper="Mean end-to-end request duration" icon={Timer}/>
        <Kpi label="P95 latency" value={fmtMs(summary.latency_p95_ms)} helper="95th percentile response duration" icon={Gauge}/>
        <Kpi label="P99 latency" value={fmtMs(summary.latency_p99_ms)} helper="99th percentile; unavailable when no samples" icon={Activity}/>
        <Kpi label="Throughput" value={`${fmtNumber(summary.throughput_per_hour,2)} req/hr`} helper={`${total.toLocaleString()} requests in ${hours} hours`} icon={Zap}/>
        <Kpi label="Success rate" value={fmtPct(success)} helper={`${summary.total_successful_requests ?? "—"} successful requests`} icon={ShieldCheck}/>
        <Kpi label="Error rate" value={fmtPct(summary.error_rate)} helper={`${summary.error_count ?? 0} failed requests`} icon={Activity}/>
        <Kpi label="Retry rate" value={fmtPct(retryRate)} helper={`${summary.llm_retries ?? 0} LLM retry attempts`} icon={Activity}/>
        <Kpi label="Timeouts" value={fmtNumber(summary.timeout_count,0)} helper="Classified timeout exceptions" icon={Timer}/>
      </section>

      <Panel title="Latency percentiles" subtitle="End-to-end request duration measured from LangSmith root spans.">
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
          {[
            ["Minimum",summary.latency_min_ms],["P50",summary.latency_p50_ms],["Average",summary.avg_latency_ms],["P95",summary.latency_p95_ms],["P99",summary.latency_p99_ms],["Maximum",summary.latency_max_ms],
          ].map(([label,value]) => <div key={String(label)} className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60"><p className="text-[10px] text-slate-500">{label}</p><p className="mt-1 font-mono text-base font-bold text-slate-900 dark:text-white">{fmtMs(value as number | null | undefined)}</p></div>)}
        </div>
        {dist && <div className="mt-5 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {[
            ["Under 500 ms",dist.under_500ms],["500–2,000 ms",dist.ms_500_2000],["2,000–5,000 ms",dist.ms_2000_5000],["> 5,000 ms",dist.over_5000ms],
          ].map(([label,count]) => <div key={String(label)} className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><div className="flex justify-between text-xs"><span className="text-slate-600 dark:text-slate-300">{label}</span><b className="font-mono text-slate-900 dark:text-white">{Number(count)}</b></div><div className="mt-2 h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-teal-500" style={{width:`${Math.min(100,Number(count)/Math.max(1,total)*100)}%`}}/></div><p className="mt-1 text-[10px] text-slate-500">{fmtPct(total ? Number(count)/total : null)}</p></div>)}
        </div>}
      </Panel>

      <Panel title="Pipeline latency breakdown" subtitle="Average time spent inside each instrumented backend stage. Only stages with telemetry are shown.">
        {stageEntries.length ? <div className="space-y-3">{stageEntries.map(([key,value]) => <div key={key}>
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs"><span className="font-medium text-slate-700 dark:text-slate-200">{stageLabels[key] ?? key.replaceAll("_"," ")}</span><span className="font-mono text-slate-600 dark:text-slate-300">{fmtMs(value.avg_ms)} · {value.samples} samples</span></div>
          <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-indigo-500" style={{width:`${Math.min(100,value.avg_ms/Math.max(1,...stageEntries.map(([,v])=>v.avg_ms))*100)}%`}}/></div>
        </div>)}</div> : <p className="text-xs text-slate-500">Stage timings will appear for requests captured after pipeline instrumentation is deployed.</p>}
        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Embedding</p><p className="mt-1 font-mono text-lg font-bold">{fmtMs(summary.avg_embedding_latency_ms)}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Pinecone vector search</p><p className="mt-1 font-mono text-lg font-bold">{fmtMs(summary.avg_vector_search_latency_ms)}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">LLM generation</p><p className="mt-1 font-mono text-lg font-bold">{fmtMs(summary.avg_generation_duration_ms)}</p></div>
        </div>
      </Panel>

      <Panel title="Streaming performance" subtitle="Gemini model-stream measurements. Inter-chunk latency is not a per-token metric; the HTTP chat API still returns a completed response.">
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <Kpi label="Average model TTFT" value={fmtMs(summary.avg_model_ttft_ms)} helper="First non-empty Gemini stream chunk" icon={Timer}/>
          <Kpi label="P95 model TTFT" value={fmtMs(summary.p95_model_ttft_ms)} helper="95th percentile first-chunk delay" icon={Timer}/>
          <Kpi label="Average inter-chunk" value={fmtMs(summary.avg_inter_chunk_latency_ms)} helper="Average gap between non-empty SDK chunks" icon={Activity}/>
          <Kpi label="P95 inter-chunk" value={fmtMs(summary.p95_inter_chunk_latency_ms)} helper="95th percentile chunk gap" icon={Activity}/>
        </div>
        <p className="mt-3 text-[10px] text-slate-500">{summary.streaming_samples ?? 0} requests include streaming telemetry. Exact user-visible TTFT and token-level ITL require streaming the response through the HTTP API and frontend.</p>
      </Panel>

      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="Traffic and latency trends" subtitle="Daily request volume and average latency from deduplicated request records.">
          {daily.length ? <div className="space-y-3">{daily.map((d) => <div key={d.date} className="grid grid-cols-[84px_1fr_92px] items-center gap-2 text-[10px]">
            <span className="text-slate-500">{d.date}</span><div className="h-3 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-teal-500" style={{width:`${d.requests/maxDaily*100}%`}}/></div><span className="text-right font-mono text-slate-600 dark:text-slate-300">{d.requests} req</span>
            <span/><div className="h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-violet-500" style={{width:`${(d.avg_latency_ms ?? 0)/maxLatency*100}%`}}/></div><span className="text-right font-mono text-slate-500">{fmtMs(d.avg_latency_ms)}</span>
          </div>)}</div> : <p className="text-xs text-slate-500">Daily trend data is not available yet.</p>}
        </Panel>
        <Panel title="Reliability and error categories" subtitle="Failure types observed in request telemetry.">
          <div className="mb-4 grid grid-cols-2 gap-3"><div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60"><p className="text-[10px] text-slate-500">Successful</p><p className="mt-1 text-xl font-bold text-emerald-600">{summary.total_successful_requests ?? "—"}</p></div><div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60"><p className="text-[10px] text-slate-500">Failed</p><p className="mt-1 text-xl font-bold text-rose-600">{summary.total_failed_requests ?? summary.error_count ?? "—"}</p></div></div>
          {errorCategories.length ? <div className="space-y-2">{errorCategories.map(([name,count])=><div key={name} className="flex items-center justify-between rounded-lg border border-slate-200 px-3 py-2 text-xs dark:border-slate-700"><span className="text-slate-700 dark:text-slate-200">{name}</span><b className="font-mono">{count}</b></div>)}</div> : <p className="text-xs text-slate-500">No categorized errors in the selected window, or error metadata is not available.</p>}
        </Panel>
      </div>

      <Panel title="Cache performance" subtitle="Exact and semantic cache results based on request-level cache status.">
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Cache hits</p><p className="mt-1 text-xl font-bold">{summary.cache_hits}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Cache hit rate</p><p className="mt-1 text-xl font-bold">{fmtPct(summary.cache_hit_rate)}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Cache misses</p><p className="mt-1 text-xl font-bold">{Math.max(0,total-summary.cache_hits)}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Exact cache hits</p><p className="mt-1 text-xl font-bold">{summary.exact_cache_hits ?? "Unavailable"}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Semantic cache hits</p><p className="mt-1 text-xl font-bold">{summary.semantic_cache_hits ?? "Unavailable"}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Average hit latency</p><p className="mt-1 text-lg font-bold">{fmtMs(summary.avg_cache_hit_latency_ms)}</p></div>
          <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-700"><p className="text-[10px] text-slate-500">Average miss latency</p><p className="mt-1 text-lg font-bold">{fmtMs(summary.avg_cache_miss_latency_ms)}</p></div>
        </div>
        <p className="mt-3 text-[10px] text-slate-500">Latency savings are not estimated without a controlled comparable baseline.</p>
      </Panel>

      <Panel title="Request performance explorer" subtitle="Recent deduplicated user requests. Use filters to find slow or failed requests.">
        <div className="mb-3 flex flex-wrap gap-2">
          <div className="relative min-w-[200px] flex-1"><Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400"/><input value={query} onChange={(e)=>setQuery(e.target.value)} placeholder="Search request, model, cache…" className="w-full rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs outline-none focus:border-teal-500 dark:border-slate-700 dark:bg-slate-950"/></div>
          <select value={statusFilter} onChange={(e)=>setStatusFilter(e.target.value)} className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs dark:border-slate-700 dark:bg-slate-950"><option value="all">All statuses</option><option value="success">Successful</option><option value="failed">Failed</option></select>
          <button onClick={exportCsv} disabled={!filteredRuns.length} className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-3 py-2 text-xs font-semibold disabled:opacity-40 dark:border-slate-700"><Download className="h-3.5 w-3.5"/>Export CSV</button>
        </div>
        <div className="overflow-x-auto"><table className="w-full min-w-[900px] text-left text-[11px]">
          <thead><tr className="border-b border-slate-200 text-slate-500 dark:border-slate-700">{["Timestamp","Request","Latency","Status","Model","Cache","Retries","Embedding","Vector search","Generation"].map((h)=><th key={h} className="px-2 py-2 font-semibold">{h}</th>)}</tr></thead>
          <tbody>{filteredRuns.map((r)=><tr key={r.request_id ?? r.run_id} className="border-b border-slate-100 dark:border-slate-800"><td className="whitespace-nowrap px-2 py-2 text-slate-500">{r.timestamp ? new Date(r.timestamp).toLocaleString() : "—"}</td><td className="max-w-[150px] truncate px-2 py-2 font-mono">{r.request_id ?? r.run_id}</td><td className="px-2 py-2 font-mono">{fmtMs(r.latency_ms)}</td><td className="px-2 py-2"><span className={r.error?"text-rose-600":"text-emerald-600"}>{r.error?"Failed":"Success"}</span></td><td className="px-2 py-2">{r.model_used || "—"}</td><td className="px-2 py-2">{r.cache_status}</td><td className="px-2 py-2">{r.retry_count ?? "—"}</td><td className="px-2 py-2 font-mono">{fmtMs(r.embedding_latency_ms)}</td><td className="px-2 py-2 font-mono">{fmtMs(r.vector_search_latency_ms)}</td><td className="px-2 py-2 font-mono">{fmtMs(r.generation_duration_ms)}</td></tr>)}
          {!filteredRuns.length && <tr><td colSpan={10} className="px-3 py-8 text-center text-slate-500">No requests match the selected filters.</td></tr>}</tbody>
        </table></div>
        <p className="mt-2 text-[10px] text-slate-500">Showing up to {runs.length} recent requests supplied by the analytics API. Request stage timings are populated only for requests captured after instrumentation is deployed.</p>
      </Panel>
    </>}
  </div>;
}
