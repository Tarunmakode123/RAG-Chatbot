"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

export default function RagPipelineAnalyticsPage() {
  const { data, langsmithUrl } = useAnalytics();
  const summary = data?.live_summary;
  const gov = data?.governance;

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
            RAG Pipeline Analytics (Retrieval, Chunks, Pruning &amp; Cache)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Measures vector search similarity, score-gap chunk pruning, Pinecone semantic cache hits, and abstention rates.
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

      {/* 5 RAG Metrics Strip */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Avg Best Similarity
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.avg_best_score !== null && summary?.avg_best_score !== undefined
              ? summary.avg_best_score.toFixed(3)
              : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            Threshold ≥ {gov?.similarity_threshold ?? 0.62}
          </span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Avg Mean Chunk Score
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.avg_similarity_score !== null && summary?.avg_similarity_score !== undefined
              ? summary.avg_similarity_score.toFixed(3)
              : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">Across kept citations</span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Chunks Kept / Retrieved
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.avg_kept_chunks ?? 0} / {summary?.avg_raw_chunks ?? 0}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            top_k={gov?.top_k ?? 6} · cap={gov?.max_context_chunks ?? 3}
          </span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Context Pruning Rate
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {fmtPct(summary?.pruned_rate)}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {summary?.pruned_count ?? 0} pruned runs
          </span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Cache &amp; Abstain Rate
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {fmtPct(summary?.cache_hit_rate)}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {summary?.cache_hits ?? 0} hits · {summary?.not_found_count ?? 0} not-found
          </span>
        </div>
      </section>

      {/* Active Retrieval Architecture Summary */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Production Retrieval Pipeline Stages
        </h3>
        <div className="grid gap-3 sm:grid-cols-4 text-xs">
          {[
            {
              step: "1. Query Embedding",
              detail: `${gov?.embed_model ?? "gemini-embedding-001"} (3072-dim RETRIEVAL_QUERY)`,
            },
            {
              step: "2. 2-Tier Cache Check",
              detail: "Tier-1 Exact normalized cache → Tier-2 Pinecone semantic cache",
            },
            {
              step: "3. Pinecone Vector Search",
              detail: `Retrieves top_k=${gov?.top_k ?? 6} section-enriched policy chunks`,
            },
            {
              step: "4. Score-Gap Pruning",
              detail: `Drops low-score noise (<${gov?.similarity_threshold ?? 0.62}) & caps to ${gov?.max_context_chunks ?? 3} chunks`,
            },
          ].map((stage) => (
            <div
              key={stage.step}
              className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 dark:border-slate-800 dark:bg-slate-800/50"
            >
              <p className="font-semibold text-slate-900 dark:text-white">{stage.step}</p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                {stage.detail}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
