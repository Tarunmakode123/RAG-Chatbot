"use client";

import React from "react";
import Link from "next/link";
import {
  ArrowDownRight,
  ArrowLeft,
  ArrowUpRight,
  CheckCircle2,
  CircleAlert,
  ExternalLink,
  FlaskConical,
  GitCompareArrows,
  ShieldCheck,
} from "lucide-react";
import comparison from "@/../public/evaluation-comparison.json";

type Metric = (typeof comparison.metrics)[number];

const pct = (value: number) => `${(value * 100).toFixed(2)}%`;
const delta = (metric: Metric) => metric.run02 - metric.run01;
const status = (score: number, threshold: number) => score >= threshold;

function StatCard({ label, value, detail, icon: Icon }: {
  label: string; value: string; detail: string; icon: React.ElementType;
}) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between text-xs font-medium text-slate-500 dark:text-slate-400">
        {label}<Icon className="h-4 w-4 text-teal-600 dark:text-teal-400" />
      </div>
      <p className="mt-2 text-2xl font-bold tracking-tight text-slate-900 dark:text-white">{value}</p>
      <p className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">{detail}</p>
    </div>
  );
}

export default function EvaluationComparisonPage() {
  const passed = comparison.metrics.filter((m) => status(m.run02, m.threshold)).length;
  const improved = comparison.metrics.filter((m) => delta(m) > 0).length;
  const declined = comparison.metrics.filter((m) => delta(m) < 0).length;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <Link href="/analytics" className="mb-3 inline-flex items-center gap-1 text-xs font-semibold text-slate-500 hover:text-teal-700 dark:hover:text-teal-400">
            <ArrowLeft className="h-3.5 w-3.5" /> Analytics overview
          </Link>
          <div className="flex items-center gap-2">
            <GitCompareArrows className="h-5 w-5 text-teal-700 dark:text-teal-400" />
            <h2 className="text-xl font-bold tracking-tight text-slate-900 dark:text-white">Evaluation comparison</h2>
          </div>
          <p className="mt-1 max-w-2xl text-sm text-slate-500 dark:text-slate-400">
            Recorded baseline vs hybrid-retrieval evaluation. Scores and run metadata load from the structured evaluation record.
          </p>
        </div>
        <a href="/evaluation-comparison.json" download className="inline-flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 shadow-sm hover:border-teal-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200">
          Export data <ArrowUpRight className="h-3.5 w-3.5" />
        </a>
      </div>

      <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Run 02 threshold pass" value={`${passed} / 8`} detail="Aggregate metrics meeting target" icon={ShieldCheck} />
        <StatCard label="Metrics improved" value={String(improved)} detail="Higher score than baseline" icon={ArrowUpRight} />
        <StatCard label="Metrics declined" value={String(declined)} detail="Lower score than baseline" icon={ArrowDownRight} />
        <StatCard label="Evaluation coverage" value={`${comparison.dataset.evaluatedCases} / ${comparison.dataset.totalCases}`} detail="Cases evaluated from golden dataset v1" icon={FlaskConical} />
      </section>

      <section className="grid gap-4 lg:grid-cols-2">
        {(["run01", "run02"] as const).map((key) => {
          const run = comparison.runs[key];
          return (
            <div key={key} className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <p className="text-sm font-bold text-slate-900 dark:text-white">{run.label}</p>
                  <p className="mt-1 text-[11px] text-slate-500">GitHub Actions run #{run.runId}</p>
                </div>
                <a href={run.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400">
                  Open run <ExternalLink className="h-3 w-3" />
                </a>
              </div>
              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
                  <p className="text-[11px] text-slate-500">Judge model</p>
                  <p className="mt-1 break-all font-mono text-xs font-semibold text-slate-800 dark:text-slate-100">{run.judgeModel}</p>
                </div>
                <div className="rounded-xl bg-slate-50 p-3 dark:bg-slate-800/60">
                  <p className="text-[11px] text-slate-500">Retrieval</p>
                  <p className="mt-1 text-xs font-semibold text-slate-800 dark:text-slate-100">{run.retrieval}</p>
                </div>
              </div>
            </div>
          );
        })}
      </section>

      <section className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
        <div className="border-b border-slate-100 px-5 py-4 dark:border-slate-800">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">Metric scorecard</h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Scores are shown as percentages. Delta = Run 02 minus Run 01; each metric has 3 applicable evaluations.</p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[760px] text-left text-xs">
            <thead className="bg-slate-50 text-[10px] uppercase tracking-wider text-slate-500 dark:bg-slate-800/70">
              <tr>
                <th className="px-5 py-3">Metric</th><th className="px-4 py-3">Threshold</th><th className="px-4 py-3">Run 01</th><th className="px-4 py-3">Run 02</th><th className="px-4 py-3">Change</th><th className="px-5 py-3">Run 02 status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {comparison.metrics.map((metric) => {
                const change = delta(metric);
                const passedMetric = status(metric.run02, metric.threshold);
                return (
                  <tr key={metric.key}>
                    <td className="px-5 py-3 font-semibold text-slate-800 dark:text-slate-100">{metric.label}</td>
                    <td className="px-4 py-3 font-mono text-slate-500">{pct(metric.threshold)}</td>
                    <td className="px-4 py-3 font-mono text-slate-600 dark:text-slate-300">{pct(metric.run01)}</td>
                    <td className="px-4 py-3 font-mono font-bold text-slate-900 dark:text-white">{pct(metric.run02)}</td>
                    <td className={`px-4 py-3 font-mono font-semibold ${change > 0 ? "text-emerald-700 dark:text-emerald-400" : change < 0 ? "text-rose-700 dark:text-rose-400" : "text-slate-500"}`}>
                      {change > 0 ? "+" : ""}{(change * 100).toFixed(2)} pp
                    </td>
                    <td className="px-5 py-3">
                      <span className={`inline-flex items-center gap-1 rounded-full px-2 py-1 text-[10px] font-bold ${passedMetric ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/50 dark:text-emerald-300" : "bg-amber-50 text-amber-700 dark:bg-amber-950/50 dark:text-amber-300"}`}>
                        {passedMetric ? <CheckCircle2 className="h-3 w-3" /> : <CircleAlert className="h-3 w-3" />}
                        {passedMetric ? "PASS" : "BELOW TARGET"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid gap-4 lg:grid-cols-5">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm lg:col-span-3 dark:border-slate-800 dark:bg-slate-900">
          <h3 className="text-sm font-bold text-slate-900 dark:text-white">What changed in Run 02</h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{comparison.optimization.id} · {comparison.optimization.name}</p>
          <ol className="mt-4 space-y-3">
            {comparison.optimization.details.map((detail, index) => (
              <li key={detail} className="flex gap-3 text-xs leading-relaxed text-slate-600 dark:text-slate-300">
                <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-teal-50 text-[11px] font-bold text-teal-800 dark:bg-teal-950 dark:text-teal-300">{index + 1}</span>
                {detail}
              </li>
            ))}
          </ol>
          <div className="mt-4 flex flex-wrap gap-2 text-[11px]">
            <span className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-slate-700 dark:bg-slate-800 dark:text-slate-200">Dense weight: {comparison.optimization.denseWeight}</span>
            <span className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-slate-700 dark:bg-slate-800 dark:text-slate-200">BM25 weight: {comparison.optimization.lexicalWeight}</span>
            <span className="rounded-lg bg-slate-100 px-2.5 py-1.5 text-slate-700 dark:bg-slate-800 dark:text-slate-200">RRF constant: {comparison.optimization.rrfConstant}</span>
          </div>
          <p className="mt-3 text-[11px] text-slate-500 dark:text-slate-400">{comparison.optimization.note}</p>
        </div>
        <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-5 lg:col-span-2 dark:border-amber-900/60 dark:bg-amber-950/20">
          <div className="flex items-center gap-2 text-sm font-bold text-amber-900 dark:text-amber-200">
            <CircleAlert className="h-4 w-4" /> Experiment caveats
          </div>
          <ul className="mt-3 space-y-2.5">
            {comparison.caveats.map((caveat) => (
              <li key={caveat} className="text-xs leading-relaxed text-amber-900/80 dark:text-amber-100/80">{caveat}</li>
            ))}
          </ul>
        </div>
      </section>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-5 py-4 text-xs dark:border-slate-800 dark:bg-slate-900">
        <div>
          <p className="font-semibold text-slate-800 dark:text-slate-100">Evaluation records</p>
          <p className="mt-1 text-slate-500">Run 01 baseline · Run 02 results · comparison notes</p>
        </div>
        <div className="flex flex-wrap gap-3">
          <a className="font-semibold text-teal-700 hover:underline dark:text-teal-400" href="https://github.com/Tarunmakode123/RAG-Chatbot/blob/fix/run02-hard-timeouts-feedback/evaluation-study/03-run-01-baseline.md" target="_blank" rel="noreferrer">Run 01 record</a>
          <a className="font-semibold text-teal-700 hover:underline dark:text-teal-400" href="https://github.com/Tarunmakode123/RAG-Chatbot/blob/fix/run02-hard-timeouts-feedback/evaluation-study/05-run-02-results.md" target="_blank" rel="noreferrer">Run 02 record</a>
          <a className="font-semibold text-teal-700 hover:underline dark:text-teal-400" href="https://github.com/Tarunmakode123/RAG-Chatbot/blob/fix/run02-hard-timeouts-feedback/evaluation-study/06-run-comparison.md" target="_blank" rel="noreferrer">Comparison notes</a>
          <a className="font-semibold text-teal-700 hover:underline dark:text-teal-400" href={comparison.source.run02CiUrl} target="_blank" rel="noreferrer">Run 02 CI</a>
        </div>
      </div>
    </div>
  );
}
