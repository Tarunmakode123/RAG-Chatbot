"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";

export default function TokensAnalyticsPage() {
  const { data, langsmithUrl, geminiUsageUrl } = useAnalytics();
  const summary = data?.live_summary;
  const tokDist = data?.token_distribution;

  if (!summary) {
    return (
      <div className="rounded-2xl border border-slate-200/90 bg-white p-8 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Loading token telemetry...
      </div>
    );
  }

  const embTok = summary.embedding_tokens ?? 0;
  const combinedInTok = summary.combined_input_tokens ?? embTok + summary.prompt_tokens;
  const reasoningTok =
    summary.reasoning_tokens ??
    Math.max(0, summary.total_tokens - (summary.prompt_tokens + summary.output_tokens));
  const geminiOutTok = summary.gemini_output_tokens ?? summary.output_tokens + reasoningTok;
  const combinedTotalTok = summary.combined_total_tokens ?? embTok + summary.total_tokens;
  const embCalls = summary.embedding_calls ?? 0;
  const llmCalls = summary.llm_calls ?? 0;
  const totalCalls = summary.total_api_calls ?? embCalls + llmCalls;
  const embTag = summary.embedding_tokens_estimated ? "~est" : "exact";
  const totalRuns = Math.max(1, summary.total_runs);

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
            Token &amp; Cost Breakdown (Retrieval + Generator)
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Shows each RAG stage separately first, then reconciles totals against Google AI Studio &amp; LangSmith.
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

      {/* Row 1: All 4 Separate Components */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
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
            className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900"
          >
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              {stat.label}
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {stat.val}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
              {stat.hint}
            </span>
          </div>
        ))}
      </section>

      {/* Row 2: Summed Totals & Budget */}
      <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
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
            hint: `Avg ${summary.avg_tokens_per_llm_run ?? summary.avg_tokens_per_query} tok / LLM run`,
          },
          {
            label: "Est. Cost / 1k · Budget",
            val: `$${summary.cost_per_1k_queries_usd.toFixed(4)}`,
            hint: `Limit ${(data?.governance?.daily_token_quota ?? 15000).toLocaleString()}/day · ${summary.quota_blocked_count} blocks`,
          },
        ].map((stat) => (
          <div
            key={stat.label}
            className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20"
          >
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              {stat.label}
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {stat.val}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {stat.hint}
            </span>
          </div>
        ))}
      </section>

      {/* Reconciliation Math + 2-Way Call Split */}
      <section className="grid gap-5 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
            Gemini AI Studio Token Addition (Retrieval + Generator)
          </h3>
          <div className="mt-3 space-y-2 font-mono text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
              <span className="text-slate-600 dark:text-slate-300">
                Combined Input (Retrieval + Prompt)
              </span>
              <span className="font-semibold text-teal-700 dark:text-teal-300">
                {embTok.toLocaleString()} + {summary.prompt_tokens.toLocaleString()} ={" "}
                {combinedInTok.toLocaleString()}
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
              <span className="text-slate-600 dark:text-slate-300">
                Visible Output + Reasoning (Generator)
              </span>
              <span className="font-semibold text-teal-700 dark:text-teal-300">
                {summary.output_tokens.toLocaleString()} + {reasoningTok.toLocaleString()} ={" "}
                {geminiOutTok.toLocaleString()}
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
              <span className="text-slate-600 dark:text-slate-300">Reasoning Formula</span>
              <span className="text-slate-800 dark:text-slate-200">
                {summary.total_tokens.toLocaleString()} − ({summary.prompt_tokens.toLocaleString()} +{" "}
                {summary.output_tokens.toLocaleString()}) = {reasoningTok.toLocaleString()}
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-slate-100 px-3 py-2.5 dark:bg-slate-800">
              <span className="font-semibold text-slate-700 dark:text-slate-200">
                Retrieval + Prompt + Visible + Reasoning
              </span>
              <span className="font-bold text-slate-900 dark:text-white">
                {embTok} + {summary.prompt_tokens} + {summary.output_tokens} + {reasoningTok} ={" "}
                {combinedTotalTok.toLocaleString()} Total
              </span>
            </div>
          </div>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              2-Way RAG Gemini Call Split
            </h3>
            <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
              Total Calls: {totalCalls}
            </span>
          </div>
          <div className="mt-3 space-y-2.5 text-xs">
            <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-3 dark:bg-slate-800/60">
              <div>
                <span className="font-semibold text-slate-800 dark:text-slate-100">
                  a. Retrieval (Embedding) Call ({embTok.toLocaleString()} tok in)
                </span>
                <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                  <code className="font-mono">gemini-embedding-001</code> · Gemini{" "}
                  <code className="font-mono">count_tokens</code>
                </span>
              </div>
              <span className="font-mono text-sm font-bold">{embCalls} calls</span>
            </div>
            <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-3 dark:bg-slate-800/60">
              <div>
                <span className="font-semibold text-slate-800 dark:text-slate-100">
                  b. Generator (LLM) Call ({summary.total_tokens.toLocaleString()} tok)
                </span>
                <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                  <code className="font-mono">gemini-2.5-flash</code> · {summary.prompt_tokens} in +{" "}
                  {summary.output_tokens} vis + {reasoningTok} reas
                </span>
              </div>
              <span className="font-mono text-sm font-bold">{llmCalls} calls</span>
            </div>
            <div className="flex items-center justify-between rounded-xl border border-dashed border-slate-300 px-3.5 py-2 font-mono text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300">
              <span>Rates: ${data?.pricing_per_1m_usd.input}/1M in · ${data?.pricing_per_1m_usd.output}/1M out</span>
              <span className="font-bold text-slate-900 dark:text-white">
                {totalCalls} calls · {combinedTotalTok.toLocaleString()} tok
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Token Usage Distribution */}
      {tokDist && (
        <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
            Per-Request Token Distribution
          </h3>
          <div className="grid gap-3 sm:grid-cols-4">
            {[
              { label: "0 tok (Cache / Guardrail)", count: tokDist.zero_tok, color: "bg-emerald-500" },
              { label: "1–600 tok (Compressed)", count: tokDist.tok_1_600, color: "bg-teal-500" },
              { label: "601–1000 tok (Standard)", count: tokDist.tok_601_1000, color: "bg-amber-500" },
              { label: "> 1000 tok (Heavy)", count: tokDist.over_1000_tok, color: "bg-rose-500" },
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
        </section>
      )}
    </div>
  );
}
