"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

export default function PerformanceAnalyticsPage() {
  const { data, hours, langsmithUrl } = useAnalytics();
  const summary = data?.live_summary;
  const dist = data?.latency_distribution;
  const totalRuns = Math.max(1, summary?.total_runs ?? 1);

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
            Performance Monitor (Latency, Throughput, Errors &amp; Retries)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Real end-to-end durations (<code className="font-mono">end_time − start_time</code>) synced from LangSmith root spans.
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

      {/* 4 Core Performance Pillars */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Median Latency (p50)
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary ? `${Math.round(summary.latency_p50_ms)} ms` : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">50th percentile response</span>
        </div>
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Tail Latency (p95)
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary ? `${Math.round(summary.latency_p95_ms)} ms` : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">95th percentile tail SLA</span>
        </div>
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Throughput
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.throughput_per_hour ?? 0} req/hr
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {summary?.total_runs ?? 0} runs in {hours}h window
          </span>
        </div>
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Errors &amp; JSON Retries
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {fmtPct(summary?.error_rate)}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {summary?.error_count ?? 0} failed · {summary?.llm_retries ?? 0} retries
          </span>
        </div>
      </section>

      {/* Complete Percentile Strip */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Full Latency Percentile Range
        </h3>
        <div className="grid gap-3 sm:grid-cols-5">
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

        {dist && (
          <div className="mt-5 grid gap-3 sm:grid-cols-4">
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
    </div>
  );
}
