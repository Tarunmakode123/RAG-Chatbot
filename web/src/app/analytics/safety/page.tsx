"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import {
  ArrowLeft,
  ArrowUpRight,
  CheckCircle2,
  ShieldAlert,
  ShieldCheck,
  Shield,
  Search,
  LockKeyhole,
  FileCheck2,
  UserRound,
  MessageSquareText,
} from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

const card =
  "rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900";
const muted = "text-xs text-slate-500 dark:text-slate-400";
const value = "mt-1.5 font-mono text-2xl font-bold text-slate-900 dark:text-white";

function Metric({
  label,
  metric,
  detail,
}: {
  label: string;
  metric: string;
  detail: string;
}) {
  return (
    <div className={card}>
      <p className={muted}>{label}</p>
      <p className={value}>{metric}</p>
      <p className="mt-1 text-[11px] text-slate-400">{detail}</p>
    </div>
  );
}

const defenseLayers = [
  {
    title: "PII protection",
    description: "Redacts Aadhaar-like IDs, PAN, Indian phone numbers and email addresses before model calls and trace logging.",
    icon: LockKeyhole,
    evidence: "Input and output redaction",
  },
  {
    title: "Prompt-injection defense",
    description: "Pattern-based checks block known jailbreaks, instruction overrides and system-prompt extraction attempts.",
    icon: ShieldAlert,
    evidence: "Rule-based input checks",
  },
  {
    title: "Scope and policy guard",
    description: "Routes greetings and courtesies, and refuses detected legal, medical and unrelated requests.",
    icon: Shield,
    evidence: "Scope classification",
  },
  {
    title: "Groundedness and citations",
    description: "Checks citations against retrieved file/page pairs and can run an LLM groundedness verifier.",
    icon: FileCheck2,
    evidence: "Citation validation + optional judge",
  },
  {
    title: "Output leak protection",
    description: "Detects protected system-prompt content and scrubs PII from generated answers.",
    icon: ShieldCheck,
    evidence: "Output guardrails",
  },
  {
    title: "User feedback",
    description: "Captures thumbs-up/down feedback to help identify answers that need review.",
    icon: MessageSquareText,
    evidence: "Feedback events",
  },
];

function flagLabel(flag: string) {
  const labels: Record<string, string> = {
    prompt_injection: "Prompt injection",
    prompt_injection_llm: "LLM injection signal",
    pii_redacted: "Input PII redacted",
    output_pii_scrubbed: "Output PII scrubbed",
    legal_medical_advice: "Legal / medical scope",
    off_topic: "Off-topic request",
    invalid_citation: "Invalid citation",
    groundedness_failed: "Groundedness failed",
    system_prompt_leak_blocked: "Prompt leak blocked",
    injection_classifier_error: "Injection classifier error",
    input_too_long: "Input too long",
    not_found: "No supporting context",
  };
  return labels[flag] ?? flag.replaceAll("_", " ");
}

export default function SafetyAnalyticsPage() {
  const { data, langsmithUrl, hours } = useAnalytics();
  const summary = data?.live_summary;
  const recentRuns = data?.recent_runs ?? [];
  const [filter, setFilter] = useState("all");
  const [search, setSearch] = useState("");

  const events = useMemo(() => {
    const q = search.trim().toLowerCase();
    return recentRuns
      .filter((run) => {
        const flags = run.flags ?? [];
        const safetyFlags = flags.filter((flag) =>
          /injection|pii|scope|off_topic|citation|grounded|prompt_leak|classifier|input_too_long/i.test(flag)
        );
        const hasSafetySignal = safetyFlags.length > 0 || Boolean(run.blocked_reason);
        const matchesFilter =
          filter === "all" ||
          (filter === "blocked" && Boolean(run.blocked_reason)) ||
          (filter === "pii" && flags.some((flag) => /pii/i.test(flag))) ||
          (filter === "injection" && flags.some((flag) => /injection|prompt_leak/i.test(flag))) ||
          (filter === "quality" && flags.some((flag) => /citation|grounded/i.test(flag))) ||
          (filter === "feedback" && run.thumbs_score != null);
        const matchesSearch =
          !q ||
          run.run_id.toLowerCase().includes(q) ||
          (run.request_id ?? "").toLowerCase().includes(q) ||
          flags.some((flag) => flag.toLowerCase().includes(q));
        return matchesFilter && matchesSearch && (filter === "all" ? hasSafetySignal || run.thumbs_score != null : true);
      })
      .slice(0, 25);
  }, [recentRuns, filter, search]);

  const recentFlags = recentRuns.flatMap((run) => run.flags ?? []);
  const countFlag = (pattern: RegExp) => recentFlags.filter((flag) => pattern.test(flag)).length;
  const qualitySignals = countFlag(/citation|grounded/i);
  const injectionSignals = countFlag(/injection|prompt_leak/i);
  const piiSignals = countFlag(/pii/i);
  const blockedReasonSignals = recentRuns.filter((run) => Boolean(run.blocked_reason)).length;
  const negativeFeedback = recentRuns.filter((run) => run.thumbs_score != null && run.thumbs_score <= 0).length;
  const feedbackCount = recentRuns.filter((run) => run.thumbs_score != null).length;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link href="/analytics" className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400">
            <ArrowLeft className="h-3.5 w-3.5" /> Back to Overview
          </Link>
          <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">Quality &amp; Safety</h2>
          <p className={muted}>Answer groundedness, relevance, guardrail activity, privacy protection and user feedback · Last {hours} hours</p>
        </div>
        <a href={langsmithUrl} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950">
          View LangSmith feedback <ArrowUpRight className="h-3.5 w-3.5" />
        </a>
      </header>

      {!data?.langsmith_connected && (
        <div className="rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-900 dark:bg-amber-950/30 dark:text-amber-200">
          Live LangSmith telemetry is unavailable. Metrics without recorded evaluation or trace data are shown as unavailable, not as zero.
        </div>
      )}

      <section>
        <div className="mb-3">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Quality scorecards</h3>
          <p className={muted}>Scores are populated only when evaluation feedback has been recorded.</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <Metric label="Faithfulness" metric={summary?.avg_faithfulness == null ? "—" : summary.avg_faithfulness.toFixed(3)} detail="Are answer claims supported by retrieved context?" />
          <Metric label="Answer relevancy" metric={summary?.avg_answer_relevancy == null ? "—" : summary.avg_answer_relevancy.toFixed(3)} detail="Does the answer address the user's question?" />
          <Metric label="Citation quality" metric={summary?.avg_citation_quality == null ? "—" : summary.avg_citation_quality.toFixed(3)} detail="Evaluator score for citation support and correctness" />
          <Metric label="Positive feedback" metric={fmtPct(summary?.thumbs_up_rate)} detail={`${summary?.thumbs_count ?? 0} feedback ratings in selected window`} />
          <Metric label="Guardrail block rate" metric={summary?.guardrail_block_rate == null ? "—" : fmtPct(summary.guardrail_block_rate)} detail={`${summary?.guardrail_block_count ?? 0} blocked requests · selected window`} />
        </div>
      </section>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Metric label="Blocked requests" metric={summary?.guardrail_block_count == null ? "—" : summary.guardrail_block_count.toLocaleString()} detail="Input policy and safety refusals" />
        <Metric label="Quota blocks" metric={summary?.quota_blocked_count == null ? "—" : summary.quota_blocked_count.toLocaleString()} detail="Requests stopped by token quota" />
        <Metric label="Injection signals" metric={recentRuns.length ? injectionSignals.toString() : "—"} detail="Recorded in the recent trace sample" />
        <Metric label="PII protection events" metric={recentRuns.length ? piiSignals.toString() : "—"} detail="Input redactions and output scrubs in sample" />
        <Metric label="Negative feedback" metric={feedbackCount ? negativeFeedback.toString() : "—"} detail={feedbackCount ? `From ${feedbackCount} rated recent traces` : "No rated recent traces"} />
        <Metric label="Safety / quality flags" metric={recentRuns.length ? (injectionSignals + piiSignals + qualitySignals + blockedReasonSignals).toString() : "—"} detail="Signals in the recent trace sample, not full-window totals" />
      </section>

      <section className={card}>
        <div className="mb-4">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Active defense layers</h3>
          <p className={muted}>Implemented controls identified in the current guardrails module. These are capability descriptions, not claims that every check is enabled on every request.</p>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {defenseLayers.map((layer) => {
            const Icon = layer.icon;
            return (
              <div key={layer.title} className="rounded-xl border border-slate-200/80 bg-slate-50/70 p-3.5 dark:border-slate-800 dark:bg-slate-800/50">
                <div className="flex items-center gap-2">
                  <span className="rounded-lg bg-teal-100 p-2 text-teal-800 dark:bg-teal-950 dark:text-teal-300"><Icon className="h-4 w-4" /></span>
                  <p className="text-xs font-semibold text-slate-900 dark:text-white">{layer.title}</p>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">{layer.description}</p>
                <p className="mt-2 text-[10px] font-medium text-teal-700 dark:text-teal-400">{layer.evidence}</p>
              </div>
            );
          })}
        </div>
      </section>

      <section className={card}>
        <div className="mb-4">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Recent safety, quality &amp; feedback events</h3>
          <p className={muted}>Up to 100 recent traces are available in the current analytics payload. Event counts are sample-based.</p>
        </div>
        <div className="mb-3 flex flex-wrap gap-2">
          <div className="relative min-w-[220px] flex-1">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search request ID or flag" className="w-full rounded-lg border border-slate-200 bg-white py-2 pl-9 pr-3 text-xs text-slate-800 outline-none focus:border-teal-500 dark:border-slate-700 dark:bg-slate-950 dark:text-white" />
          </div>
          <select value={filter} onChange={(event) => setFilter(event.target.value)} className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-white">
            <option value="all">All signals</option>
            <option value="blocked">Blocked requests</option>
            <option value="injection">Prompt injection</option>
            <option value="pii">PII protection</option>
            <option value="quality">Groundedness / citation</option>
            <option value="feedback">User feedback</option>
          </select>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-[10px] uppercase tracking-wider text-slate-500 dark:border-slate-800">
                <th className="py-2 pr-3">Request</th>
                <th className="py-2 pr-3">Timestamp</th>
                <th className="py-2 pr-3">Signals</th>
                <th className="py-2 pr-3">Feedback</th>
                <th className="py-2">Trace</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {events.length ? events.map((run) => (
                <tr key={run.run_id}>
                  <td className="max-w-[180px] truncate py-2.5 pr-3 font-mono text-slate-600 dark:text-slate-300">{run.request_id ?? run.run_id}</td>
                  <td className="py-2.5 pr-3 text-slate-500">{new Date(run.timestamp).toLocaleString()}</td>
                  <td className="py-2.5 pr-3">
                    <div className="flex max-w-[320px] flex-wrap gap-1">
                      {(run.flags ?? []).length ? run.flags.map((flag) => (
                        <span key={flag} className="rounded-md bg-amber-50 px-2 py-1 text-[10px] font-medium text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">{flagLabel(flag)}</span>
                      )) : run.blocked_reason ? (
                        <span className="rounded-md bg-amber-50 px-2 py-1 text-[10px] text-amber-800 dark:bg-amber-950/40 dark:text-amber-300">{flagLabel(run.blocked_reason)}</span>
                      ) : <span className="text-slate-400">No recorded flags</span>}
                    </div>
                  </td>
                  <td className="py-2.5 pr-3">{run.thumbs_score == null ? "Not rated" : run.thumbs_score > 0 ? "👍 Positive" : "👎 Negative"}</td>
                  <td className="py-2.5">{run.run_url ? <a href={run.run_url} target="_blank" rel="noopener noreferrer" className="font-semibold text-teal-700 hover:underline dark:text-teal-400">Open <ArrowUpRight className="inline h-3 w-3" /></a> : "—"}</td>
                </tr>
              )) : (
                <tr><td colSpan={5} className="py-8 text-center text-slate-500">No events match this filter in the recent trace sample.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-900/60">
        <div className="flex items-start gap-2">
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-600" />
          <div>
            <p className="text-xs font-semibold text-slate-900 dark:text-white">Evaluation coverage note</p>
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500 dark:text-slate-400">
              Faithfulness and answer relevancy are displayed from recorded evaluator feedback. Retrieval precision/recall, MRR, NDCG, citation-quality scores and safe-refusal benchmark scores require a labelled evaluation run; they are not inferred from similarity scores or guardrail counts. PII and injection counts shown here are recent-trace samples, not complete historical totals.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
