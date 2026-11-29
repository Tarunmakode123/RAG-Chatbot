"use client";

import React from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink } from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

export default function SafetyAnalyticsPage() {
  const { data, langsmithUrl } = useAnalytics();
  const summary = data?.live_summary;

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
            Quality, Groundedness &amp; Safety
          </h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Monitors prompt-injection defense, out-of-scope blocking, user feedback, and online faithfulness/relevancy scores.
          </p>
        </div>

        <a
          href={langsmithUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950"
        >
          <span>View Feedback in LangSmith</span>
          <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </div>

      {/* 4 Quality & Safety Cards */}
      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Guardrail Blocks
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.guardrail_block_count ?? 0}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {fmtPct(summary?.guardrail_block_rate)} of total requests
          </span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            User Feedback (👍)
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {fmtPct(summary?.thumbs_up_rate)}
          </p>
          <span className="font-mono text-[10px] text-slate-400">
            {summary?.thumbs_count ?? 0} ratings logged
          </span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Online Faithfulness
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.avg_faithfulness !== null && summary?.avg_faithfulness !== undefined
              ? summary.avg_faithfulness.toFixed(3)
              : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">LangSmith / DeepEval score</span>
        </div>

        <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">
            Answer Relevancy
          </span>
          <p className="mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white">
            {summary?.avg_answer_relevancy !== null && summary?.avg_answer_relevancy !== undefined
              ? summary.avg_answer_relevancy.toFixed(3)
              : "—"}
          </p>
          <span className="font-mono text-[10px] text-slate-400">LangSmith online evaluator</span>
        </div>
      </section>

      {/* Guardrail Layers Card */}
      <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-300">
          Active Defense Layers
        </h3>
        <div className="grid gap-3 sm:grid-cols-4 text-xs">
          {[
            {
              title: "PII Redaction",
              desc: "Masks Aadhaar, PAN, phone, and email before LLM calls and LangSmith trace logging.",
            },
            {
              title: "Prompt Injection Gate",
              desc: "Blocks jailbreaks, system-prompt extraction, and untrusted instruction overrides.",
            },
            {
              title: "Policy Scope Filter",
              desc: "Refuses off-topic, medical, and legal queries while fast-pathing greetings cleanly.",
            },
            {
              title: "Citation Verification",
              desc: "Output guardrail checks every [File p.X] citation against retrieved chunks.",
            },
          ].map((layer) => (
            <div
              key={layer.title}
              className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 dark:border-slate-800 dark:bg-slate-800/50"
            >
              <p className="font-semibold text-slate-900 dark:text-white">{layer.title}</p>
              <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
                {layer.desc}
              </p>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
