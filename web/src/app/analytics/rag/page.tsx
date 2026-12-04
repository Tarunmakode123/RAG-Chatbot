"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import {
  ArrowDown,
  ArrowLeft,
  ArrowUpRight,
  CheckCircle2,
  Database,
  Layers3,
  Search,
  Zap,
} from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

const cardClass =
  "rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900";
const muted = "text-xs text-slate-500 dark:text-slate-400";
const valueClass = "mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white";

function MetricCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail: string;
}) {
  return (
    <div className={cardClass}>
      <p className={muted}>{label}</p>
      <p className={valueClass}>{value}</p>
      <p className="mt-1 text-[11px] text-slate-400">{detail}</p>
    </div>
  );
}

function Stage({
  number,
  title,
  detail,
  icon: Icon,
}: {
  number: string;
  title: string;
  detail: string;
  icon: React.ElementType;
}) {
  return (
    <div className="flex min-w-0 items-start gap-3 rounded-xl border border-slate-200 bg-slate-50/80 p-3 dark:border-slate-800 dark:bg-slate-800/40">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-teal-100 text-teal-800 dark:bg-teal-950 dark:text-teal-300">
        <Icon className="h-4 w-4" />
      </span>
      <div className="min-w-0">
        <p className="text-xs font-semibold text-slate-900 dark:text-white">
          <span className="mr-1 text-slate-400">{number}.</span>{title}
        </p>
        <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
          {detail}
        </p>
      </div>
    </div>
  );
}

export default function RagPipelineAnalyticsPage() {
  const { data, langsmithUrl, hours } = useAnalytics();
  const summary = data?.live_summary;
  const gov = data?.governance;
  const [retrievalFilter, setRetrievalFilter] = useState("all");
  const [retrievalSearch, setRetrievalSearch] = useState("");
  const [retrievalPage, setRetrievalPage] = useState(0);
  const runs = data?.recent_runs ?? [];
  const retrievalRuns = (data?.retrieval_runs ?? runs).filter(
    (run) =>
      run.raw_chunks !== undefined ||
      run.kept_chunks !== undefined ||
      run.best_score !== null && run.best_score !== undefined ||
      run.not_found_hit
  );
  const scoredRuns = retrievalRuns.filter(
    (run) => run.best_score !== null && run.best_score !== undefined
  );
  const scoreBuckets = summary?.retrieval_score_distribution ?? [];
  const chunkScoreBuckets = summary?.chunk_score_distribution ?? [];
  const maxScoreBucket = Math.max(1, ...scoreBuckets.map((bucket) => bucket.count));
  const maxChunkScoreBucket = Math.max(1, ...chunkScoreBuckets.map((bucket) => bucket.count));
  const filteredRetrievalRuns = useMemo(() => {
    const query = retrievalSearch.trim().toLowerCase();
    return retrievalRuns.filter((run) => {
      const matchesSearch = !query ||
        (run.request_id ?? run.run_id).toLowerCase().includes(query) ||
        run.run_id.toLowerCase().includes(query);
      const isLowScore = run.not_found_hit || run.error ||
        (run.best_score != null && run.best_score < (gov?.similarity_threshold ?? 0.62));
      const matchesFilter = retrievalFilter === "all" ||
        (retrievalFilter === "issues" && isLowScore) ||
        (retrievalFilter === "not_found" && run.not_found_hit) ||
        (retrievalFilter === "pruned" && run.context_pruned) ||
        (retrievalFilter === "success" && !isLowScore);
      return matchesSearch && matchesFilter;
    });
  }, [retrievalRuns, retrievalSearch, retrievalFilter, gov?.similarity_threshold]);
  const retrievalPageSize = 10;
  const retrievalPageCount = Math.max(1, Math.ceil(filteredRetrievalRuns.length / retrievalPageSize));
  const visibleRetrievalRuns = filteredRetrievalRuns.slice(
    retrievalPage * retrievalPageSize,
    (retrievalPage + 1) * retrievalPageSize
  );
  const totalRaw = retrievalRuns.reduce((sum, run) => sum + (run.raw_chunks ?? 0), 0);
  const totalKept = retrievalRuns.reduce((sum, run) => sum + (run.kept_chunks ?? 0), 0);
  const retrievalLatency = summary?.avg_vector_search_latency_ms;
  const embeddingLatency = summary?.avg_embedding_latency_ms;
  const cacheHitLatency = summary?.avg_cache_hit_latency_ms;
  const cacheMissLatency = summary?.avg_cache_miss_latency_ms;
  const notFound = summary?.retrieval_not_found_count ?? summary?.not_found_count ?? 0;
  const retrievalCount = summary?.retrieval_query_count ?? 0;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link
            href="/analytics"
            className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Overview
          </Link>
          <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">
            RAG Pipeline Observability
          </h2>
          <p className={muted}>
            Retrieval quality, chunk selection, cache behavior and pipeline timing · Last {hours} hours
          </p>
        </div>
        <a
          href={langsmithUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
        >
          Inspect LangSmith traces <ArrowUpRight className="h-3.5 w-3.5" />
        </a>
      </header>

      {!data?.langsmith_connected && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
          Live LangSmith telemetry is not connected. Retrieval metrics will appear when trace data is available.
        </div>
      )}

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard
          label="Average best similarity"
          value={summary?.avg_best_score == null ? "—" : summary.avg_best_score.toFixed(3)}
          detail={`Configured threshold: ${gov?.similarity_threshold ?? "—"}`}
        />
        <MetricCard
          label="Average chunk similarity"
          value={summary?.avg_similarity_score == null ? "—" : summary.avg_similarity_score.toFixed(3)}
          detail="Mean score across retained source chunks"
        />
        <MetricCard
          label="Average chunks kept"
          value={summary?.avg_kept_chunks == null ? "—" : summary.avg_kept_chunks.toFixed(1)}
          detail={`Average retrieved: ${summary?.avg_raw_chunks == null ? "—" : summary.avg_raw_chunks.toFixed(1)}`}
        />
        <MetricCard
          label="Context pruning rate"
          value={fmtPct(summary?.pruned_rate)}
          detail={`${summary?.pruned_count ?? 0} pruned requests`}
        />
        <MetricCard
          label="Cache hit rate"
          value={fmtPct(summary?.cache_hit_rate)}
          detail={`${summary?.exact_cache_hits ?? 0} exact · ${summary?.semantic_cache_hits ?? 0} semantic hits`}
        />
      </section>

      <section className={cardClass}>
        <div className="mb-4">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Production RAG execution flow</h3>
          <p className={muted}>The cache can short-circuit embedding, vector search and generation when a valid cached answer is found.</p>
        </div>
        <div className="grid gap-2 md:grid-cols-2 xl:grid-cols-4">
          <Stage number="1" title="Incoming query" detail="Question and conversation context received" icon={Search} />
          <Stage number="2" title="Exact cache" detail="Normalized-query lookup before retrieval" icon={Zap} />
          <Stage number="3" title="Semantic cache" detail="Similarity-based cached response lookup" icon={Database} />
          <Stage number="4" title="Query embedding" detail={`${gov?.embed_model ?? "Embedding model"} · query vector`} icon={Layers3} />
          <Stage number="5" title="Pinecone retrieval" detail={`Top-K = ${gov?.top_k ?? "—"} candidate chunks`} icon={Search} />
          <Stage number="6" title="Score pruning" detail={`Threshold = ${gov?.similarity_threshold ?? "—"} · context cap = ${gov?.max_context_chunks ?? "—"}`} icon={CheckCircle2} />
          <Stage number="7" title="Context assembly" detail="Retained chunks and source metadata are prepared" icon={Layers3} />
          <Stage number="8" title="LLM generation" detail={gov?.llm_model ?? "Configured generation model"} icon={Zap} />
        </div>
        <div className="mt-3 flex items-center justify-center gap-2 text-xs font-semibold text-teal-700 dark:text-teal-400">
          Response returned <ArrowDown className="h-3.5 w-3.5" />
        </div>
      </section>

      <div className="grid gap-4 xl:grid-cols-2">
        <section className={cardClass}>
          <div className="mb-4 flex items-start justify-between gap-3">
            <div>
              <h3 className="text-sm font-bold text-slate-900 dark:text-white">Best-match similarity distribution</h3>
              <p className={muted}>Distribution of recorded best chunk scores across retrieval requests</p>
            </div>
            <span className="rounded-lg bg-slate-100 px-2 py-1 text-[10px] font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">
              {scoredRuns.length ? `${scoredRuns.length} recent scored` : "Score samples"}
            </span>
          </div>
          {scoreBuckets.length ? (
            <div className="space-y-3">
              {scoreBuckets.map((bucket) => (
                <div key={bucket.label}>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="text-slate-600 dark:text-slate-300">{bucket.label}</span>
                    <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">{bucket.count}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div
                      className="h-full rounded-full bg-teal-600"
                      style={{ width: `${(bucket.count / maxScoreBucket) * 100}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-8 text-center text-xs text-slate-500">No retrieval score samples recorded in this time window.</p>
          )}
        </section>

        <section className={cardClass}>
          <div className="mb-4">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Individual retrieved chunk scores</h3>
            <p className={muted}>Distribution across all returned Pinecone candidates, not just the best match · {summary?.chunk_score_sample_count ?? 0} score samples</p>
          </div>
          {chunkScoreBuckets.length ? (
            <div className="space-y-3">
              {chunkScoreBuckets.map((bucket) => (
                <div key={bucket.label}>
                  <div className="mb-1 flex justify-between text-[11px]">
                    <span className="text-slate-600 dark:text-slate-300">{bucket.label}</span>
                    <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">{bucket.count}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                    <div className="h-full rounded-full bg-indigo-500" style={{ width: `${(bucket.count / maxChunkScoreBucket) * 100}%` }} />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="py-8 text-center text-xs text-slate-500">Individual chunk scores are not available yet. New traces will populate this chart.</p>
          )}
        </section>

        <section className={cardClass}>
          <div className="mb-4">
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Chunk retrieval funnel</h3>
            <p className={muted}>Actual retrieved and retained chunk totals from the recent trace sample</p>
          </div>
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl bg-slate-50 p-4 dark:bg-slate-800/60">
              <p className={muted}>Retrieved chunks</p>
              <p className={valueClass}>{retrievalRuns.length ? totalRaw.toLocaleString() : "—"}</p>
            </div>
            <div className="rounded-xl bg-slate-50 p-4 dark:bg-slate-800/60">
              <p className={muted}>Retained chunks</p>
              <p className={valueClass}>{retrievalRuns.length ? totalKept.toLocaleString() : "—"}</p>
            </div>
          </div>
          <div className="mt-4 h-3 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
            <div
              className="h-full rounded-full bg-teal-600"
              style={{ width: totalRaw > 0 ? `${Math.min(100, (totalKept / totalRaw) * 100)}%` : "0%" }}
            />
          </div>
          <div className="mt-2 flex justify-between text-[11px] text-slate-500">
            <span>Retained: {totalRaw > 0 ? fmtPct(totalKept / totalRaw) : "—"}</span>
            <span>Sample: {retrievalRuns.length} traces</span>
          </div>
          <p className="mt-3 text-[11px] text-slate-400">
            This funnel uses the recent trace sample; headline averages above use the full selected analytics window.
          </p>
        </section>
      </div>

      <section className={cardClass}>
        <div className="mb-4">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Cache &amp; retrieval outcomes</h3>
          <p className={muted}>Cache counters and no-context outcomes from the selected analytics window</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {[
            { label: "Exact cache hits", value: summary?.exact_cache_hits },
            { label: "Semantic cache hits", value: summary?.semantic_cache_hits },
            { label: "Retrieval not found", value: notFound },
            { label: "Retrieval requests", value: retrievalCount },
          ].map((item) => (
            <div key={item.label} className="rounded-xl border border-slate-200 p-3 dark:border-slate-800">
              <p className={muted}>{item.label}</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900 dark:text-white">
                {item.value === undefined ? "—" : item.value.toLocaleString()}
              </p>
            </div>
          ))}
        </div>
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
            <p className={muted}>Average cache-hit latency</p>
            <p className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-white">
              {cacheHitLatency == null ? "—" : `${cacheHitLatency.toFixed(1)} ms`}
            </p>
          </div>
          <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
            <p className={muted}>Average cache-miss latency</p>
            <p className="mt-1 font-mono text-lg font-semibold text-slate-900 dark:text-white">
              {cacheMissLatency == null ? "—" : `${cacheMissLatency.toFixed(1)} ms`}
            </p>
          </div>
        </div>
      </section>

      <section className={cardClass}>
        <div className="mb-4">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Retrieval latency breakdown</h3>
          <p className={muted}>Average recorded stage timings; missing instrumentation is shown as unavailable</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-3">
          {[
            { label: "Query embedding", value: embeddingLatency },
            { label: "Pinecone vector search", value: retrievalLatency },
            { label: "LLM generation", value: summary?.avg_generation_duration_ms },
          ].map((item) => (
            <div key={item.label} className="rounded-xl border border-slate-200 p-3 dark:border-slate-800">
              <p className={muted}>{item.label}</p>
              <p className="mt-1 font-mono text-xl font-bold text-slate-900 dark:text-white">
                {item.value == null ? "Unavailable" : `${item.value.toFixed(1)} ms`}
              </p>
            </div>
          ))}
        </div>
      </section>

      <section className={cardClass}>
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-slate-900 dark:text-white">Retrieval history &amp; issue explorer</h3>
            <p className={muted}>Latest 100 retrieval-related traces · filter and search by request ID</p>
          </div>
          <span className="text-[11px] text-slate-400">{filteredRetrievalRuns.length} matching · {retrievalRuns.length} loaded</span>
        </div>
        <div className="mb-3 flex flex-wrap gap-2">
          <input
            value={retrievalSearch}
            onChange={(event) => { setRetrievalSearch(event.target.value); setRetrievalPage(0); }}
            placeholder="Search request or run ID"
            className="min-w-[220px] flex-1 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 outline-none focus:border-teal-500 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
          />
          <select
            value={retrievalFilter}
            onChange={(event) => { setRetrievalFilter(event.target.value); setRetrievalPage(0); }}
            className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-white"
          >
            <option value="all">All retrievals</option>
            <option value="issues">Issues / low score</option>
            <option value="not_found">No context</option>
            <option value="pruned">Context pruned</option>
            <option value="success">Successful retrievals</option>
          </select>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[650px] text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-3">Request</th>
                <th className="py-2 pr-3">Best score</th>
                <th className="py-2 pr-3">Retrieved</th>
                <th className="py-2 pr-3">Kept</th>
                <th className="py-2 pr-3">Outcome</th>
                <th className="py-2">Trace</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {visibleRetrievalRuns.length ? (
                visibleRetrievalRuns.map((run) => (
                  <tr key={run.run_id}>
                    <td className="max-w-[220px] truncate py-2.5 pr-3 font-mono text-slate-600 dark:text-slate-300">{run.request_id ?? run.run_id}</td>
                    <td className="py-2.5 pr-3 font-mono">{run.best_score == null ? "Unavailable" : run.best_score.toFixed(3)}</td>
                    <td className="py-2.5 pr-3 font-mono">{run.raw_chunks ?? "—"}</td>
                    <td className="py-2.5 pr-3 font-mono">{run.kept_chunks ?? "—"}</td>
                    <td className="py-2.5 pr-3">
                      <span className="rounded-md bg-slate-100 px-2 py-1 text-[10px] font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                        {run.not_found_hit ? "No context" : run.error ? "Error" : run.context_pruned ? "Pruned" : run.best_score != null && run.best_score < (gov?.similarity_threshold ?? 0.62) ? "Below threshold" : "Retrieved"}
                      </span>
                    </td>
                    <td className="py-2.5">
                      {run.run_url ? <a href={run.run_url} target="_blank" rel="noopener noreferrer" className="font-semibold text-teal-700 hover:underline dark:text-teal-400">Open <ArrowUpRight className="inline h-3 w-3" /></a> : "—"}
                    </td>
                  </tr>
                ))
              ) : (
                <tr><td colSpan={6} className="py-8 text-center text-slate-500">No retrieval records match these filters.</td></tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex items-center justify-between text-xs text-slate-500">
          <span>Page {retrievalPage + 1} of {retrievalPageCount}</span>
          <div className="flex gap-2">
            <button type="button" disabled={retrievalPage === 0} onClick={() => setRetrievalPage((page) => Math.max(0, page - 1))} className="rounded-lg border border-slate-200 px-3 py-1.5 disabled:opacity-40 dark:border-slate-700">Previous</button>
            <button type="button" disabled={retrievalPage + 1 >= retrievalPageCount} onClick={() => setRetrievalPage((page) => Math.min(retrievalPageCount - 1, page + 1))} className="rounded-lg border border-slate-200 px-3 py-1.5 disabled:opacity-40 dark:border-slate-700">Next</button>
          </div>
        </div>
      </section>

      <section className={cardClass}>
        <div className="mb-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Active retrieval configuration</h3>
          <p className={muted}>Runtime settings reported by the backend · Pinecone configured: {gov?.pinecone_index_configured === undefined ? "Unknown" : gov.pinecone_index_configured ? "Yes" : "No"}</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          {[
            { label: "Embedding model", value: gov?.embed_model },
            { label: "Generator model", value: gov?.llm_model },
            { label: "Top-K", value: gov?.top_k },
            { label: "Context chunk cap", value: gov?.max_context_chunks },
            { label: "Similarity threshold", value: gov?.similarity_threshold },
            { label: "Pinecone namespace", value: gov?.pinecone_namespace },
            { label: "Pinecone index host", value: gov?.pinecone_index_host },
            { label: "Semantic cache", value: gov?.semantic_cache_enabled === undefined ? undefined : gov.semantic_cache_enabled ? "Enabled" : "Disabled" },
            { label: "Semantic cache threshold", value: gov?.semantic_cache_threshold },
            { label: "Context score gap", value: gov?.context_score_gap },
            { label: "Maximum context characters", value: gov?.max_context_chars },
          ].map((item) => (
            <div key={item.label} className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
              <p className={muted}>{item.label}</p>
              <p className="mt-1 break-words font-mono text-sm font-semibold text-slate-900 dark:text-white">{item.value ?? "Unavailable"}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
