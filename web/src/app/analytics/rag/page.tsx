"use client";

import React, { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Activity, ArrowLeft, BookOpen, BrainCircuit, CheckCircle2, CircleHelp,
  Database, ExternalLink, FileText, Gauge, Layers3, Search, ShieldCheck,
  Sparkles, Workflow, XCircle,
} from "lucide-react";
import { useAnalytics } from "@/context/AnalyticsContext";
import { fmtPct } from "@/types/analytics";

type TabId = "overview" | "documents" | "chunking" | "embeddings" | "retrieval" | "context" | "citations" | "evaluation";
type HealthInfo = { status?: string; vector_db?: string; index_loaded?: boolean; total_chunks?: number; env?: string };

const tabs: { id: TabId; label: string; icon: React.ElementType }[] = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "documents", label: "Documents", icon: FileText },
  { id: "chunking", label: "Chunking", icon: Layers3 },
  { id: "embeddings", label: "Embeddings", icon: BrainCircuit },
  { id: "retrieval", label: "Retrieval", icon: Search },
  { id: "context", label: "Context & Generation", icon: Workflow },
  { id: "citations", label: "Citations", icon: BookOpen },
  { id: "evaluation", label: "Evaluation", icon: ShieldCheck },
];

function Metric({ label, value, hint, icon: Icon }: { label: string; value: React.ReactNode; hint?: string; icon?: React.ElementType }) {
  return (
    <div className="rounded-2xl border border-slate-200/90 bg-white p-4 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-medium text-slate-500 dark:text-slate-400">{label}</span>
        {Icon ? <Icon className="h-4 w-4 text-teal-600 dark:text-teal-400" /> : null}
      </div>
      <p className="mt-2 font-mono text-2xl font-bold tracking-tight text-slate-900 dark:text-white">{value}</p>
      {hint ? <p className="mt-1 text-[10px] text-slate-400">{hint}</p> : null}
    </div>
  );
}

function Panel({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
      <div className="mb-4">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white">{title}</h3>
        {description ? <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">{description}</p> : null}
      </div>
      {children}
    </section>
  );
}

function ValueRow({ label, value, note }: { label: string; value: React.ReactNode; note?: string }) {
  return (
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 py-3 last:border-0 dark:border-slate-800">
      <div>
        <p className="text-xs font-medium text-slate-700 dark:text-slate-200">{label}</p>
        {note ? <p className="mt-0.5 text-[10px] text-slate-400">{note}</p> : null}
      </div>
      <span className="font-mono text-xs font-semibold text-slate-900 dark:text-white">{value}</span>
    </div>
  );
}

function Unavailable({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="flex gap-3 rounded-xl border border-dashed border-amber-300 bg-amber-50/70 p-4 dark:border-amber-900 dark:bg-amber-950/20">
      <CircleHelp className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
      <div>
        <p className="text-xs font-semibold text-slate-800 dark:text-slate-100">{title}</p>
        <p className="mt-1 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400">{detail}</p>
      </div>
    </div>
  );
}

function formatMs(value: number | null | undefined) {
  return value === null || value === undefined ? "—" : `${Math.round(value).toLocaleString()} ms`;
}

export default function RagPipelineAnalyticsPage() {
  const { data, langsmithUrl, hours } = useAnalytics();
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [healthError, setHealthError] = useState(false);
  const summary = data?.live_summary;
  const gov = data?.governance;
  const runs = data?.recent_runs ?? [];

  useEffect(() => {
    let cancelled = false;
    fetch("/api/health", { cache: "no-store" })
      .then((response) => {
        if (!response.ok) throw new Error("Health endpoint unavailable");
        return response.json() as Promise<HealthInfo>;
      })
      .then((result) => { if (!cancelled) setHealth(result); })
      .catch(() => { if (!cancelled) setHealthError(true); });
    return () => { cancelled = true; };
  }, []);

  const stageRows = useMemo(() => {
    const entries = Object.entries(summary?.stage_latency_summary ?? {});
    return entries.sort((a, b) => (b[1]?.avg_ms ?? 0) - (a[1]?.avg_ms ?? 0));
  }, [summary?.stage_latency_summary]);

  const tabTitle = tabs.find((tab) => tab.id === activeTab)?.label ?? "Overview";

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <Link href="/analytics" className="inline-flex items-center gap-1 text-xs font-semibold text-teal-700 hover:underline dark:text-teal-400">
            <ArrowLeft className="h-3.5 w-3.5" /><span>Back to Overview</span>
          </Link>
          <h2 className="mt-1 text-lg font-bold text-slate-900 dark:text-white">RAG Pipeline Monitor</h2>
          <p className="text-xs text-slate-500 dark:text-slate-400">Ingestion, chunking, embeddings, retrieval, context, citations and answer quality.</p>
        </div>
        <a href={langsmithUrl} target="_blank" rel="noopener noreferrer" className="inline-flex items-center gap-1.5 rounded-xl bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-teal-800 dark:bg-teal-500 dark:text-slate-950">
          Inspect LangSmith <ExternalLink className="h-3.5 w-3.5" />
        </a>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-[10px]">
        <span className="rounded-full bg-slate-100 px-2.5 py-1 font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">Window: {hours}h</span>
        <span className="rounded-full bg-slate-100 px-2.5 py-1 font-semibold text-slate-600 dark:bg-slate-800 dark:text-slate-300">Source: live telemetry</span>
        {health?.index_loaded ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 font-semibold text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300"><CheckCircle2 className="h-3 w-3" /> Pinecone ready</span>
        ) : health ? (
          <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 font-semibold text-amber-700 dark:bg-amber-950/40 dark:text-amber-300"><XCircle className="h-3 w-3" /> Index not ready</span>
        ) : healthError ? (
          <span className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-500 dark:bg-slate-800">Health status unavailable</span>
        ) : null}
      </div>

      <nav className="flex gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-slate-50 p-1 dark:border-slate-800 dark:bg-slate-950" aria-label="RAG pipeline sections">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button key={id} onClick={() => setActiveTab(id)} className={`inline-flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-2 text-[11px] font-semibold transition ${activeTab === id ? "bg-teal-600 text-white shadow-sm" : "text-slate-500 hover:bg-white hover:text-slate-900 dark:hover:bg-slate-800 dark:hover:text-white"}`}>
            <Icon className="h-3.5 w-3.5" />{label}
          </button>
        ))}
      </nav>

      <div className="flex items-center justify-between">
        <h3 className="text-sm font-bold text-slate-900 dark:text-white">{tabTitle}</h3>
        <span className="text-[10px] text-slate-400">Metrics reflect available samples only</span>
      </div>

      {activeTab === "overview" && (
        <div className="space-y-5">
          <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Metric label="Total RAG requests" value={summary?.total_runs ?? "—"} icon={Activity} hint="Distinct user queries in selected window" />
            <Metric label="Best similarity" value={summary?.avg_best_score == null ? "—" : summary.avg_best_score.toFixed(3)} icon={Search} hint={`Configured threshold: ${gov?.similarity_threshold ?? "—"}`} />
            <Metric label="Average chunks kept" value={summary?.avg_kept_chunks == null ? "—" : summary.avg_kept_chunks.toFixed(2)} icon={Layers3} hint={`Raw retrieved: ${summary?.avg_raw_chunks == null ? "—" : summary.avg_raw_chunks.toFixed(2)}`} />
            <Metric label="Cache hit rate" value={fmtPct(summary?.cache_hit_rate)} icon={Sparkles} hint={`${summary?.cache_hits ?? 0} exact/semantic cache hits`} />
            <Metric label="Average retrieval latency" value={formatMs(summary?.avg_vector_search_latency_ms)} icon={Gauge} />
            <Metric label="Embedding latency" value={formatMs(summary?.avg_embedding_latency_ms)} icon={BrainCircuit} />
            <Metric label="Generation latency" value={formatMs(summary?.avg_generation_duration_ms)} icon={Workflow} />
            <Metric label="Not-found rate" value={fmtPct(summary?.not_found_rate)} icon={CircleHelp} hint={`${summary?.not_found_count ?? 0} not-found responses`} />
          </section>

          <Panel title="Production retrieval flow" description="Current implemented path based on repository configuration and runtime telemetry.">
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-4">
              {[
                ["01", "Query embedding", gov?.embed_model ?? "Configured model", "Embedding vector created"],
                ["02", "Cache lookup", "Exact → semantic cache", "Cache may bypass retrieval"],
                ["03", "Pinecone search", `Top-K: ${gov?.top_k ?? "—"}`, "Vector similarity search"],
                ["04", "Context pruning", `Threshold: ${gov?.similarity_threshold ?? "—"}`, `Context cap: ${gov?.max_context_chunks ?? "—"}`],
              ].map(([number, title, detail, note]) => (
                <div key={number} className="rounded-xl border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-800/50">
                  <span className="font-mono text-[10px] font-bold text-teal-600">{number}</span>
                  <p className="mt-1 text-xs font-bold text-slate-900 dark:text-white">{title}</p>
                  <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-300">{detail}</p>
                  <p className="mt-1 text-[10px] text-slate-400">{note}</p>
                </div>
              ))}
            </div>
          </Panel>

          <Panel title="Pipeline stage latency" description="Stage averages reported by LangSmith traces. Stages without samples are omitted.">
            {stageRows.length ? <div className="space-y-3">
              {stageRows.map(([name, value]) => {
                const max = Math.max(...stageRows.map(([, item]) => item.avg_ms), 1);
                return <div key={name}>
                  <div className="mb-1 flex justify-between gap-3 text-[11px]"><span className="font-medium text-slate-700 dark:text-slate-200">{name.replaceAll("_", " ")}</span><span className="font-mono text-slate-500">{formatMs(value.avg_ms)} · {value.samples} samples</span></div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800"><div className="h-full rounded-full bg-teal-500" style={{ width: `${(value.avg_ms / max) * 100}%` }} /></div>
                </div>;
              })}
            </div> : <Unavailable title="No stage timing samples" detail="Stage-level timings will appear after completed requests produce trace metadata." />}
          </Panel>
        </div>
      )}

      {activeTab === "documents" && (
        <div className="space-y-4">
          <Panel title="Vector index health" description="Live readiness check from the backend health endpoint.">
            <div className="grid gap-3 sm:grid-cols-3">
              <Metric label="Vector database" value={health?.vector_db ?? "—"} icon={Database} />
              <Metric label="Indexed vectors" value={health?.total_chunks?.toLocaleString() ?? "—"} icon={Layers3} />
              <Metric label="Environment" value={health?.env ?? "—"} icon={Activity} />
            </div>
          </Panel>
          <Unavailable title="Document registry and ingestion history are not persisted yet" detail="The current ingestion workflow is a CLI process. It does not expose a durable document inventory, file sizes, processing timestamps, page extraction outcomes or per-document error history. These require an ingestion registry and event persistence before a truthful document table can be shown." />
          <Panel title="Current source documents" description="The repository demo includes two fictional policy handbooks. This is repository content, not a live Pinecone document inventory.">
            <div className="space-y-2">
              {["Brightwave_HR_Policy_Handbook.pdf", "Brightwave_IT_Security_Policy.pdf"].map((name) => (
                <div key={name} className="flex items-center gap-3 rounded-xl border border-slate-200 p-3 dark:border-slate-800">
                  <FileText className="h-4 w-4 text-teal-600" /><span className="text-xs font-medium text-slate-700 dark:text-slate-200">{name}</span><span className="ml-auto text-[10px] text-slate-400">Repository sample</span>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {activeTab === "chunking" && (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-3">
            <Metric label="Average retrieved chunks" value={summary?.avg_raw_chunks == null ? "—" : summary.avg_raw_chunks.toFixed(2)} />
            <Metric label="Average kept chunks" value={summary?.avg_kept_chunks == null ? "—" : summary.avg_kept_chunks.toFixed(2)} />
            <Metric label="Context pruning rate" value={fmtPct(summary?.pruned_rate)} />
          </div>
          <Panel title="Active chunking and retrieval configuration">
            <ValueRow label="Chunking strategy" value="Recursive character splitting" />
            <ValueRow label="Default chunk size" value="800 characters" />
            <ValueRow label="Default overlap" value="150 characters" />
            <ValueRow label="Page isolation" value="Enabled" note="Chunks retain their source page for citation accuracy." />
            <ValueRow label="Retrieval Top-K" value={gov?.top_k ?? "—"} />
            <ValueRow label="Maximum context chunks" value={gov?.max_context_chunks ?? "—"} />
          </Panel>
          <Unavailable title="Full chunk distribution requires ingestion records" detail="Minimum/maximum chunk length, chunk histogram, per-document chunk counts and rejected/empty chunk counts are not currently persisted. The values above are runtime retrieval counts, not total indexed chunk inventory." />
          <Panel title="Chunk-size experiment options">
            <div className="grid gap-3 sm:grid-cols-3">
              {[400, 800, 1200].map((size) => <div key={size} className="rounded-xl border border-slate-200 p-3 dark:border-slate-800"><p className="font-mono text-xl font-bold text-slate-900 dark:text-white">{size}</p><p className="text-[10px] text-slate-500">characters per chunk</p><p className="mt-2 text-[10px] text-slate-400">Namespace: chunk-{size}</p></div>)}
            </div>
            <p className="mt-3 text-[10px] text-slate-400">These are supported experiment configurations, not confirmation that all three namespaces currently contain vectors.</p>
          </Panel>
        </div>
      )}

      {activeTab === "embeddings" && (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Metric label="Embedding model" value={gov?.embed_model ?? "—"} />
            <Metric label="Embedding API calls" value={summary?.total_embedding_api_calls ?? "—"} />
            <Metric label="Embedding tokens" value={summary?.embedding_tokens == null ? "Unavailable" : summary.embedding_tokens.toLocaleString()} />
            <Metric label="Average embedding latency" value={formatMs(summary?.avg_embedding_latency_ms)} />
          </div>
          <Panel title="Embedding metadata quality">
            <ValueRow label="Usage metadata complete" value={summary?.embedding_metadata_complete == null ? "—" : summary.embedding_metadata_complete ? "Complete" : "Partial"} />
            <ValueRow label="Missing usage records" value={summary?.embedding_missing_count ?? "—"} />
            <ValueRow label="Average tokens per query" value={summary?.avg_embedding_tokens_per_query ?? "—"} />
            <ValueRow label="Embedding dimension" value={health?.index_loaded ? "Index dimension not exposed by health API" : "—"} />
          </Panel>
          <Unavailable title="Embedding failure and document-level usage breakdown unavailable" detail="Runtime API-call telemetry provides aggregate usage, but the current ingestion CLI does not persist embedding attempts, per-document token counts or a durable embedding failure history." />
        </div>
      )}

      {activeTab === "retrieval" && (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Metric label="Average best score" value={summary?.avg_best_score == null ? "—" : summary.avg_best_score.toFixed(3)} />
            <Metric label="Average mean score" value={summary?.avg_similarity_score == null ? "—" : summary.avg_similarity_score.toFixed(3)} />
            <Metric label="Average vector search latency" value={formatMs(summary?.avg_vector_search_latency_ms)} />
            <Metric label="Not-found responses" value={summary?.not_found_count ?? "—"} />
          </div>
          <Panel title="Retrieval configuration">
            <ValueRow label="Vector database" value="Pinecone Serverless" />
            <ValueRow label="Namespace" value="Configured production namespace" />
            <ValueRow label="Embedding model" value={gov?.embed_model ?? "—"} />
            <ValueRow label="Similarity threshold" value={gov?.similarity_threshold ?? "—"} />
            <ValueRow label="Top-K" value={gov?.top_k ?? "—"} />
            <ValueRow label="Metadata filtering" value="Supported by retriever API; per-query usage not summarized" />
          </Panel>
          <Unavailable title="Per-query Top-K result inspector needs richer trace payloads" detail="Current analytics aggregates similarity and chunk counts. It does not return each retrieved chunk's text, ID, rank and score for every query. We should add a privacy-safe trace detail endpoint before showing this inspector." />
          <Panel title="Recent request trace sample" description="Anonymized operational fields from recent LangSmith runs. Query text and document snippets are intentionally not exposed here.">
            {runs.length ? <div className="overflow-x-auto"><table className="w-full text-left text-[11px]"><thead className="text-slate-400"><tr><th className="pb-2 pr-3">Timestamp</th><th className="pb-2 pr-3">Latency</th><th className="pb-2 pr-3">Embedding</th><th className="pb-2 pr-3">Vector search</th><th className="pb-2 pr-3">Cache</th><th className="pb-2">Status</th></tr></thead><tbody>{runs.slice(0, 12).map((run) => <tr key={run.run_id} className="border-t border-slate-100 dark:border-slate-800"><td className="py-2 pr-3 text-slate-500">{new Date(run.timestamp).toLocaleString()}</td><td className="py-2 pr-3 font-mono">{formatMs(run.latency_ms)}</td><td className="py-2 pr-3 font-mono">{formatMs(run.embedding_latency_ms)}</td><td className="py-2 pr-3 font-mono">{formatMs(run.vector_search_latency_ms)}</td><td className="py-2 pr-3">{run.cache_status}</td><td className="py-2">{run.error ? <span className="text-rose-500">Error</span> : <span className="text-emerald-600">Completed</span>}</td></tr>)}</tbody></table></div> : <Unavailable title="No recent traces" detail="Completed LangSmith root runs will appear here." />}
          </Panel>
        </div>
      )}

      {activeTab === "context" && (
        <div className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <Metric label="Average chunks kept" value={summary?.avg_kept_chunks == null ? "—" : summary.avg_kept_chunks.toFixed(2)} />
            <Metric label="Pruning rate" value={fmtPct(summary?.pruned_rate)} />
            <Metric label="Generation duration" value={formatMs(summary?.avg_generation_duration_ms)} />
            <Metric label="LLM retries" value={summary?.llm_retries ?? "—"} />
          </div>
          <Panel title="Context and generation settings">
            <ValueRow label="Maximum context chunks" value={gov?.max_context_chunks ?? "—"} />
            <ValueRow label="Context pruning threshold" value={gov?.similarity_threshold ?? "—"} />
            <ValueRow label="Generation model" value={gov?.llm_model ?? "—"} />
            <ValueRow label="Average prompt tokens" value={summary?.prompt_tokens == null ? "Unavailable" : summary.prompt_tokens.toLocaleString()} />
            <ValueRow label="Average output tokens" value={summary?.output_tokens == null ? "Unavailable" : summary.output_tokens.toLocaleString()} />
            <ValueRow label="Model first-token latency" value={formatMs(summary?.avg_model_ttft_ms)} note="Only available when streaming samples exist." />
          </Panel>
          <Unavailable title="Context token count and truncation telemetry not yet captured" detail="Current traces record retrieval counts and model token usage, but do not separately persist assembled-context tokens, truncation events or duplicate-chunk removal counts." />
          <Unavailable title="Reranking is not implemented in the current pipeline" detail="The current workflow applies similarity-threshold filtering and score-gap pruning. No cross-encoder or dedicated reranking model is present, so reranking metrics are intentionally not displayed." />
        </div>
      )}

      {activeTab === "citations" && (
        <div className="space-y-4">
          <Panel title="Citation design" description="The assistant returns file and page references and validates citations against the retrieved source chunks.">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-800"><BookOpen className="h-4 w-4 text-teal-600" /><p className="mt-2 text-xs font-semibold text-slate-900 dark:text-white">Page-level source attribution</p><p className="mt-1 text-[11px] text-slate-500">Each ingested chunk retains its source PDF and page number.</p></div>
              <div className="rounded-xl border border-slate-200 p-3 dark:border-slate-800"><ShieldCheck className="h-4 w-4 text-teal-600" /><p className="mt-2 text-xs font-semibold text-slate-900 dark:text-white">Citation validation</p><p className="mt-1 text-[11px] text-slate-500">Output guardrails check that cited file/page pairs exist in retrieved context.</p></div>
            </div>
          </Panel>
          <Unavailable title="Citation coverage metrics are not separately aggregated yet" detail="The current dashboard does not calculate citation coverage, invalid citation rate, missing citation rate or citation precision across the selected time window. A dedicated citation evaluation record is required." />
        </div>
      )}

      {activeTab === "evaluation" && (
        <div className="space-y-4">
          <Panel title="Existing evaluation framework" description="These evaluation capabilities already exist in the repository. Live scores appear only when evaluation results have been produced and persisted.">
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
              {["Recall@K", "Precision@K", "MRR", "NDCG@K", "Hit Rate@K", "Faithfulness", "Answer Relevancy", "Contextual Precision", "Contextual Recall", "Contextual Relevancy", "Policy Correctness", "Citation Quality", "Safe Refusal"].map((name) => <div key={name} className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 dark:border-slate-800"><CheckCircle2 className="h-3.5 w-3.5 text-teal-600" /><span className="text-[11px] text-slate-700 dark:text-slate-200">{name}</span></div>)}
            </div>
          </Panel>
          <div className="grid gap-3 sm:grid-cols-2">
            <a href="https://github.com/Tarunmakode123/RAG-Chatbot/tree/main/eval" target="_blank" rel="noopener noreferrer" className="rounded-xl border border-slate-200 p-4 transition hover:border-teal-400 dark:border-slate-800"><p className="text-xs font-bold text-slate-900 dark:text-white">Offline evaluation suite <ExternalLink className="ml-1 inline h-3 w-3" /></p><p className="mt-1 text-[11px] text-slate-500">Golden dataset, component and pipeline evaluation, metric thresholds.</p></a>
            <a href="https://github.com/Tarunmakode123/RAG-Chatbot/blob/main/scripts/online_eval.py" target="_blank" rel="noopener noreferrer" className="rounded-xl border border-slate-200 p-4 transition hover:border-teal-400 dark:border-slate-800"><p className="text-xs font-bold text-slate-900 dark:text-white">Online evaluation <ExternalLink className="ml-1 inline h-3 w-3" /></p><p className="mt-1 text-[11px] text-slate-500">Scheduled sampled-trace evaluation with reference-free quality metrics.</p></a>
          </div>
          <Unavailable title="Evaluation run history is not connected to this dashboard" detail="Evaluation scripts and metric definitions exist, but there is no unified persistent evaluation-run API feeding per-run scores, failed cases and trend charts into this page yet." />
          <Panel title="Available live quality signals">
            <ValueRow label="Average faithfulness" value={summary?.avg_faithfulness == null ? "—" : fmtPct(summary.avg_faithfulness)} />
            <ValueRow label="Average answer relevancy" value={summary?.avg_answer_relevancy == null ? "—" : fmtPct(summary.avg_answer_relevancy)} />
            <ValueRow label="User feedback samples" value={summary?.thumbs_count ?? "—"} />
            <ValueRow label="Positive feedback rate" value={fmtPct(summary?.thumbs_up_rate)} />
          </Panel>
        </div>
      )}
    </div>
  );
}
