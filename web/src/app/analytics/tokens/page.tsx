"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, CheckCircle2, AlertTriangle, Coins, DollarSign, ExternalLink } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";

function fmtOptInt(val: number | null | undefined, emptyLabel = "Unavailable"): string {
  if (val === null || val === undefined) return emptyLabel;
  return val.toLocaleString();
}

function fmtOptUsd(val: number | null | undefined, digits = 6, emptyLabel = "Unavailable"): string {
  if (val === null || val === undefined) return emptyLabel;
  return `$${val.toFixed(digits)}`;
}

export default function TokensAnalyticsPage() {
  const { data, loading, errorMsg, langsmithUrl, geminiUsageUrl } = useAnalytics();
  const summary = data?.live_summary;
  const tokDist = data?.token_distribution;

  if (loading && !summary) {
    return (
      <div className="rounded-2xl border border-slate-200/90 bg-white p-8 text-center text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900">
        Loading token &amp; cost telemetry...
      </div>
    );
  }

  if (!summary) {
    return (
      <div className="rounded-2xl border border-amber-200 bg-amber-50 p-6 text-center text-xs text-amber-800 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
        Token &amp; cost telemetry is currently unavailable{errorMsg ? `: ${errorMsg}` : "."}
      </div>
    );
  }

  const embTok = summary.embedding_tokens;
  const promptTok = summary.prompt_tokens;
  const visOutTok = summary.output_tokens;
  const reasoningTok = summary.reasoning_tokens;
  const genTotalTok = summary.total_generator_tokens ?? summary.total_tokens;
  const ragTotalTok = summary.total_rag_tokens ?? summary.combined_total_tokens ?? null;
  const combinedInTok = summary.combined_input_tokens ?? null;
  const geminiOutTok = summary.gemini_output_tokens ?? null;

  const userQueries = summary.total_user_queries ?? summary.total_runs;
  const conversations = summary.total_conversations;
  const embCalls = summary.total_embedding_api_calls ?? summary.embedding_calls ?? 0;
  const genCalls = summary.total_generator_api_calls ?? summary.llm_calls ?? 0;
  const totalCalls = summary.total_api_calls ?? embCalls + genCalls;
  const okReqs = summary.total_successful_requests ?? (summary.total_runs - (summary.error_count ?? 0));
  const errReqs = summary.total_failed_requests ?? summary.error_count ?? 0;
  const retries = summary.llm_retries ?? 0;

  const avgGenPerQuery = summary.avg_generator_tokens_per_query ?? summary.avg_tokens_per_query;
  const avgRagPerQuery = summary.avg_total_rag_tokens_per_query ?? null;
  const avgEmbPerQuery = summary.avg_embedding_tokens_per_query ?? null;

  const recon = summary.reconciliation;
  const reconStatus = recon?.status ?? "incomplete_metadata";
  const hasToolUse =
    summary.tool_use_prompt_tokens !== null && summary.tool_use_prompt_tokens !== undefined;
  const hasCached =
    summary.cached_content_tokens !== null && summary.cached_content_tokens !== undefined;
  const hasInModality =
    summary.input_tokens_by_modality && Object.keys(summary.input_tokens_by_modality).length > 0;
  const hasOutModality =
    summary.output_tokens_by_modality && Object.keys(summary.output_tokens_by_modality).length > 0;
  const hasExtraMetadata = hasToolUse || hasCached || hasInModality || hasOutModality;

  const totalRunsDenom = Math.max(1, userQueries);
  const catalogEntries = Object.values(data?.pricing_catalog ?? {});

  const embCost = summary.embedding_cost_usd;
  const nonCachedCost = summary.non_cached_input_cost_usd;
  const cachedCost = summary.cached_input_cost_usd;
  const genInCost = summary.generator_input_cost_usd;
  const genOutCost = summary.generator_output_cost_usd;
  const totalSpend = summary.estimated_cost_usd;
  const costStatus = summary.cost_status ?? "pricing_unavailable";

  return (
    <div className="space-y-8">
      {/* Page Title & Verification Actions */}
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
            Authoritative Gemini <code className="font-mono">usageMetadata</code> accounting, request reconciliation, and model-tier pricing.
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

      {/* ================================================================= */}
      {/* PART 1: TOKEN USAGE BREAKDOWN                                      */}
      {/* ================================================================= */}
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Coins className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              Part 1 · Token Usage Breakdown
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
            <span>Queries: {userQueries}</span>
            <span>·</span>
            <span>Conversations: {conversations !== null && conversations !== undefined ? conversations : "Untracked"}</span>
            <span>·</span>
            <span>API Calls: {totalCalls} ({embCalls} ret + {genCalls} gen)</span>
            <span>·</span>
            <span>OK: {okReqs} / Err: {errReqs} / Retries: {retries}</span>
          </div>
        </div>

        {/* Row 1: All 4 Separate Raw Token Components */}
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              a. Retrieval (Embedding) Tokens
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptInt(embTok)}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
              {summary.embedding_missing_count
                ? `${summary.embedding_missing_count} call(s) missing metadata`
                : `Avg ${avgEmbPerQuery !== null ? avgEmbPerQuery.toFixed(2) : "—"} tok/query`}
            </span>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              b.1 Generator Prompt Tokens
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {promptTok.toLocaleString()}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
              Gemini promptTokenCount
            </span>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              b.2 Generator Output (Visible)
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {visOutTok.toLocaleString()}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
              Gemini candidatesTokenCount
            </span>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              b.3 Generator Reasoning Tokens
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptInt(reasoningTok, "Unavailable")}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400 dark:text-slate-500">
              {reasoningTok === null
                ? "thoughtsTokenCount missing"
                : summary.reasoning_missing_count
                  ? `Partial (${summary.reasoning_missing_count} missing metadata)`
                  : "Direct thoughtsTokenCount"}
            </span>
          </div>
        </section>

        {/* Row 2: Summed RAG Totals & Exact Distinct-Query Averages */}
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              Total Generator Tokens
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {genTotalTok.toLocaleString()}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              Authoritative totalTokenCount · Input+Emb:{" "}
              {combinedInTok !== null ? combinedInTok.toLocaleString() : "Incomplete"}
            </span>
          </div>

          <div className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              Total Combined RAG Tokens
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptInt(ragTotalTok, "Incomplete")}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {embTok !== null
                ? `${embTok} retrieval + ${genTotalTok} generator`
                : "Retrieval tokens missing (cannot sum)"}
            </span>
          </div>

          <div className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              Avg Generator Tokens / Query
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {avgGenPerQuery.toFixed(2)} tok
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {genTotalTok.toLocaleString()} ÷ {userQueries} user queries
            </span>
          </div>

          <div className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              Avg Total RAG Tokens / Query
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {avgRagPerQuery !== null ? `${avgRagPerQuery.toFixed(2)} tok` : "Incomplete"}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              {ragTotalTok !== null
                ? `${ragTotalTok.toLocaleString()} ÷ ${userQueries} user queries`
                : "Requires verified retrieval tokens"}
            </span>
          </div>
        </section>

        {/* Additional Token Metadata (Displayed ONLY when actual metadata exists) */}
        {hasExtraMetadata && (
          <section className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h4 className="mb-2.5 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
              Additional Gemini Token Metadata
            </h4>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4 text-xs">
              {hasCached && (
                <div className="rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                  <span className="text-[11px] text-slate-500">Cached Content Tokens</span>
                  <p className="mt-0.5 font-mono text-sm font-bold">
                    {summary.cached_content_tokens?.toLocaleString()}
                  </p>
                </div>
              )}
              {hasToolUse && (
                <div className="rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                  <span className="text-[11px] text-slate-500">Tool-Use Prompt Tokens</span>
                  <p className="mt-0.5 font-mono text-sm font-bold">
                    {summary.tool_use_prompt_tokens?.toLocaleString()}
                  </p>
                </div>
              )}
              {hasInModality && (
                <div className="rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                  <span className="text-[11px] text-slate-500">Input by Modality</span>
                  <p className="mt-0.5 font-mono text-xs font-semibold">
                    {Object.entries(summary.input_tokens_by_modality ?? {})
                      .map(([k, v]) => `${k}: ${v.toLocaleString()}`)
                      .join(" · ")}
                  </p>
                </div>
              )}
              {hasOutModality && (
                <div className="rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                  <span className="text-[11px] text-slate-500">Output by Modality</span>
                  <p className="mt-0.5 font-mono text-xs font-semibold">
                    {Object.entries(summary.output_tokens_by_modality ?? {})
                      .map(([k, v]) => `${k}: ${v.toLocaleString()}`)
                      .join(" · ")}
                  </p>
                </div>
              )}
            </div>
          </section>
        )}

        {/* TOKEN USAGE RECONCILIATION + 2-Way Call Split */}
        <section className="grid gap-5 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                TOKEN USAGE RECONCILIATION (Generator Only)
              </h4>
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                  reconStatus === "matched"
                    ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                    : reconStatus === "mismatched"
                      ? "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300"
                      : "bg-amber-50 text-amber-700 dark:bg-amber-950/60 dark:text-amber-300"
                }`}
              >
                {reconStatus === "matched" ? (
                  <CheckCircle2 className="h-3 w-3" />
                ) : (
                  <AlertTriangle className="h-3 w-3" />
                )}
                {reconStatus === "matched"
                  ? "Matched"
                  : reconStatus === "mismatched"
                    ? "Mismatched"
                    : reconStatus === "not_applicable"
                      ? "No generator calls"
                      : "Incomplete metadata"}
              </span>
            </div>

            <div className="mt-3 space-y-2 font-mono text-xs">
              <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                <span className="text-slate-600 dark:text-slate-300">
                  Gemini-Reported totalTokenCount
                </span>
                <span className="font-bold text-slate-900 dark:text-white">
                  {fmtOptInt(recon?.api_reported_total, "Unavailable")}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                <span className="text-slate-600 dark:text-slate-300">
                  Locally Calculated (Prompt + Output + Reasoning)
                </span>
                <span className="font-semibold text-slate-900 dark:text-white">
                  {fmtOptInt(recon?.locally_calculated_total, "Incomplete")}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60">
                <span className="text-slate-600 dark:text-slate-300">
                  Difference (Reported − Local)
                </span>
                <span className="font-semibold text-slate-900 dark:text-white">
                  {recon?.difference !== null && recon?.difference !== undefined
                    ? `${recon.difference > 0 ? "+" : ""}${recon.difference}`
                    : "Incomplete"}
                </span>
              </div>
              <div className="flex items-center justify-between rounded-xl bg-slate-100 px-3 py-2 text-[11px] text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                <span>AI Studio Output (Vis + Reas)</span>
                <span className="font-semibold text-teal-700 dark:text-teal-300">
                  {geminiOutTok !== null
                    ? `${visOutTok} + ${reasoningTok ?? 0} = ${geminiOutTok}`
                    : "Incomplete reasoning"}
                </span>
              </div>
            </div>
            <p className="mt-2.5 text-[11px] text-slate-500 dark:text-slate-400">
              Embedding tokens are excluded from generator reconciliation. Missing fields remain explicit instead of subtracted.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex items-center justify-between">
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
                2-Way RAG Request &amp; API Call Accounting
              </h4>
              <span className="rounded-full bg-teal-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-teal-800 dark:bg-teal-950/60 dark:text-teal-300">
                API Calls: {totalCalls}
              </span>
            </div>
            <div className="mt-3 space-y-2.5 text-xs">
              <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-2.5 dark:bg-slate-800/60">
                <div>
                  <span className="font-semibold text-slate-800 dark:text-slate-100">
                    a. Retrieval (Embedding) Calls ({fmtOptInt(embTok)} tok in)
                  </span>
                  <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                    <code className="font-mono">{data?.governance?.embed_model ?? "gemini-embedding-001"}</code>
                  </span>
                </div>
                <span className="font-mono text-sm font-bold">{embCalls} calls</span>
              </div>
              <div className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-2.5 dark:bg-slate-800/60">
                <div>
                  <span className="font-semibold text-slate-800 dark:text-slate-100">
                    b. Generator (LLM) Calls ({genTotalTok.toLocaleString()} tok total)
                  </span>
                  <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                    <code className="font-mono">{data?.governance?.llm_model ?? "gemini-2.5-flash"}</code> ·{" "}
                    {promptTok} in + {visOutTok} vis + {reasoningTok ?? "?"} reas
                  </span>
                </div>
                <span className="font-mono text-sm font-bold">{genCalls} calls</span>
              </div>
              <div className="grid grid-cols-3 gap-2 rounded-xl border border-dashed border-slate-300 px-3 py-2 font-mono text-[11px] text-slate-600 dark:border-slate-700 dark:text-slate-300">
                <span>Queries: {userQueries}</span>
                <span>Success/Fail: {okReqs}/{errReqs}</span>
                <span className="text-right">Retries: {retries}</span>
              </div>
            </div>
          </div>
        </section>

        {/* Per-Request Token Distribution */}
        {tokDist && (
          <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h4 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
              Per-Query Generator Token Distribution
            </h4>
            <div className="grid gap-3 sm:grid-cols-4">
              {[
                { label: "0 tok (Cache / Guardrail)", count: tokDist.zero_tok, color: "bg-emerald-500" },
                { label: "1–600 tok (Compressed)", count: tokDist.tok_1_600, color: "bg-teal-500" },
                { label: "601–1000 tok (Standard)", count: tokDist.tok_601_1000, color: "bg-amber-500" },
                { label: "> 1000 tok (Heavy)", count: tokDist.over_1000_tok, color: "bg-rose-500" },
              ].map((bucket) => {
                const pct = Math.round((bucket.count / totalRunsDenom) * 100);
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

      {/* ================================================================= */}
      {/* VISUAL SEPARATOR LINE BETWEEN TOKEN PART & COST PART               */}
      {/* ================================================================= */}
      <div className="relative py-2">
        <div className="border-t-2 border-slate-200 dark:border-slate-800" />
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <DollarSign className="h-4 w-4 text-teal-700 dark:text-teal-400" />
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              Part 2 · Cost &amp; Budget Breakdown
            </h3>
          </div>
          <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
            Status: {costStatus} · Verified Billing:{" "}
            {summary.verified_billing_cost_usd !== null &&
            summary.verified_billing_cost_usd !== undefined
              ? fmtOptUsd(summary.verified_billing_cost_usd)
              : "Unavailable (Est. only)"}
          </span>
        </div>
      </div>

      {/* ================================================================= */}
      {/* PART 2: COST & SPEND BREAKDOWN                                     */}
      {/* ================================================================= */}
      <div className="space-y-5">
        <section className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              a. Embedding Cost
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptUsd(embCost)}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400">
              {embTok !== null ? `${embTok.toLocaleString()} billable tok` : "Tokens unavailable"}
            </span>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              b.1 Generator Input Cost
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptUsd(genInCost)}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400">
              Non-cached: {fmtOptUsd(nonCachedCost)} · Cached: {fmtOptUsd(cachedCost)}
            </span>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              b.2 + b.3 Output &amp; Reasoning Cost
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptUsd(genOutCost)}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-400">
              {reasoningTok !== null
                ? `(${visOutTok} vis + ${reasoningTok} reas, billed once)`
                : `${visOutTok} vis only (reasoning missing)`}
            </span>
          </div>

          <div className="rounded-2xl border border-teal-200/80 bg-teal-50/40 p-4 shadow-sm dark:border-teal-900/50 dark:bg-teal-950/20">
            <span className="block text-[11px] font-medium text-teal-800 dark:text-teal-300">
              Total Estimated Cost
            </span>
            <span className="mt-1.5 block font-mono text-2xl font-bold text-slate-900 dark:text-white">
              {fmtOptUsd(totalSpend)}
            </span>
            <span className="mt-1 block font-mono text-[10px] text-slate-500 dark:text-slate-400">
              Per 1k queries:{" "}
              {summary.cost_per_1k_queries_usd !== null &&
              summary.cost_per_1k_queries_usd !== undefined
                ? `$${summary.cost_per_1k_queries_usd.toFixed(4)}`
                : "Unavailable"}
            </span>
          </div>
        </section>

        {/* Centralized Model Pricing Catalog & Daily Budget Limits */}
        <section className="grid gap-5 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              Centralized Model Pricing Rules
            </h4>
            <div className="mt-3 space-y-2 text-xs">
              {catalogEntries.map((spec) => (
                <div
                  key={spec.model_name}
                  className="rounded-xl bg-slate-50 px-3 py-2.5 dark:bg-slate-800/60"
                >
                  <div className="flex items-center justify-between font-mono">
                    <span className="font-semibold text-slate-800 dark:text-slate-100">
                      {spec.model_name} ({spec.model_role})
                    </span>
                    <span className="text-[11px] text-slate-500">
                      {spec.provider} · {spec.pricing_tier} · {spec.effective_date}
                    </span>
                  </div>
                  <div className="mt-1 flex flex-wrap gap-3 font-mono text-[11px] text-slate-600 dark:text-slate-300">
                    <span>
                      In:{" "}
                      {spec.input_price_per_1m !== null ? `$${spec.input_price_per_1m}/1M` : "Unavailable"}
                    </span>
                    <span>
                      Out:{" "}
                      {spec.output_price_per_1m !== null ? `$${spec.output_price_per_1m}/1M` : "N/A"}
                    </span>
                    <span>
                      Cached:{" "}
                      {spec.cached_input_price_per_1m !== null
                        ? `$${spec.cached_input_price_per_1m}/1M`
                        : "N/A"}
                    </span>
                    <span>Thinking: {spec.reasoning_pricing_treatment}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 dark:text-slate-200">
              Cost Per Model &amp; Daily Budget Limits
            </h4>
            <div className="mt-3 space-y-2.5 text-xs">
              {(data?.model_breakdown ?? []).map((m) => (
                <div
                  key={`${m.role}-${m.model}`}
                  className="flex items-center justify-between rounded-xl bg-slate-50 px-3.5 py-2.5 dark:bg-slate-800/60"
                >
                  <div>
                    <span className="font-mono font-semibold text-slate-800 dark:text-slate-100">
                      {m.model}
                    </span>
                    <span className="block text-[11px] text-slate-500 dark:text-slate-400">
                      {m.role} · {m.calls} calls · {fmtOptInt(m.total_tokens)} tok
                    </span>
                  </div>
                  <span className="font-mono text-sm font-bold text-slate-900 dark:text-white">
                    {m.pricing_available === false
                      ? "Pricing unavailable"
                      : fmtOptUsd(m.estimated_cost_usd)}
                  </span>
                </div>
              ))}

              <div className="rounded-xl border border-slate-200/80 px-3.5 py-3 dark:border-slate-800">
                <div className="flex items-center justify-between text-slate-600 dark:text-slate-300">
                  <span>Daily Per-User Token Budget</span>
                  <span className="font-mono font-bold text-slate-900 dark:text-white">
                    {(data?.governance?.daily_token_quota ?? 15000).toLocaleString()} tok/day
                  </span>
                </div>
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                  <span>
                    Rate limit: {data?.governance?.rate_limit_per_minute ?? 20} req/min
                  </span>
                  <span className="font-mono">Quota blocks: {summary.quota_blocked_count}</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
