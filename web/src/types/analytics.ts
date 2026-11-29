export interface SummaryMetrics {
  total_runs: number;
  llm_runs?: number;
  throughput_per_hour?: number;
  latency_min_ms?: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_max_ms?: number;
  avg_latency_ms: number;
  embedding_tokens?: number;
  embedding_tokens_estimated?: boolean;
  prompt_tokens: number;
  combined_input_tokens?: number;
  output_tokens: number;
  reasoning_tokens?: number;
  gemini_output_tokens?: number;
  total_tokens: number;
  combined_total_tokens?: number;
  embedding_calls?: number;
  llm_calls?: number;
  total_api_calls?: number;
  llm_retries?: number;
  avg_tokens_per_query: number;
  avg_tokens_per_llm_run?: number;
  estimated_cost_usd: number;
  cost_per_1k_queries_usd: number;
  error_count?: number;
  error_rate: number;
  guardrail_block_count: number;
  guardrail_block_rate: number;
  quota_blocked_count: number;
  cache_hits: number;
  cache_hit_rate: number;
  avg_best_score?: number | null;
  avg_similarity_score?: number | null;
  avg_raw_chunks?: number;
  avg_kept_chunks?: number;
  pruned_count?: number;
  pruned_rate?: number;
  not_found_count?: number;
  not_found_rate?: number;
  thumbs_count: number;
  thumbs_up_rate: number | null;
  avg_faithfulness: number | null;
  avg_answer_relevancy: number | null;
}

export interface UserBreakdownRow extends SummaryMetrics {
  user_hash: string;
}

export interface ModelBreakdownRow {
  model: string;
  role: string;
  calls: number;
  input_tokens: number;
  output_tokens: number;
  reasoning_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
}

export interface GovernanceConfig {
  daily_token_quota: number;
  rate_limit_per_minute: number;
  top_k: number;
  max_context_chunks: number;
  similarity_threshold: number;
  embed_model: string;
  llm_model: string;
  fast_model?: string;
}

export interface RecentRun {
  run_id: string;
  run_url?: string;
  user_hash?: string;
  timestamp: string;
  latency_ms: number;
  embedding_tokens?: number;
  prompt_tokens?: number;
  combined_input_tokens?: number;
  output_tokens?: number;
  reasoning_tokens?: number;
  gemini_output_tokens?: number;
  total_tokens: number;
  combined_total_tokens?: number;
  embedding_calls?: number;
  llm_calls?: number;
  cache_status: string;
  model_used?: string;
  flags: string[];
  tags: string[];
  error: boolean;
  thumbs_score: number | null;
}

export interface BenchmarkRecord {
  version: string;
  items_evaluated: number;
  avg_tokens_per_query: number;
  est_cost_per_1k_usd: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  cache_hit_rate?: number;
  deepeval?: Record<string, number>;
}

export interface AnalyticsPayload {
  synced_at: string;
  project: string;
  langsmith_project_url?: string;
  hours: number;
  langsmith_connected: boolean;
  langsmith_error: string | null;
  pricing_per_1m_usd: { input: number; output: number };
  governance?: GovernanceConfig;
  live_summary: SummaryMetrics;
  latency_distribution?: {
    under_500ms: number;
    ms_500_2000: number;
    ms_2000_5000: number;
    over_5000ms: number;
  };
  token_distribution?: {
    zero_tok: number;
    tok_1_600: number;
    tok_601_1000: number;
    over_1000_tok: number;
  };
  model_breakdown?: ModelBreakdownRow[];
  user_breakdown?: UserBreakdownRow[];
  experiments: Record<string, SummaryMetrics>;
  recent_runs: RecentRun[];
  benchmarks: {
    baseline: BenchmarkRecord | null;
    advanced: BenchmarkRecord | null;
  };
}

export function pctDelta(before: number, after: number): string {
  if (!before) return "—";
  const diff = ((after - before) / before) * 100;
  const sign = diff > 0 ? "+" : "";
  return `${sign}${diff.toFixed(1)}%`;
}

export function fmtPct(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${(value * 100).toFixed(1)}%`;
}
