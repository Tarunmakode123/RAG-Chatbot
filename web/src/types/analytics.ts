export interface ReconciliationRequestRow {
  request_id: string;
  model: string;
  api_reported_total: number | null;
  locally_calculated_total: number | null;
  difference: number | null;
  status: "matched" | "mismatched" | "incomplete_metadata" | "not_applicable";
}

export interface ReconciliationSummary {
  status: "matched" | "mismatched" | "incomplete_metadata" | "not_applicable";
  matched_count: number;
  mismatched_count: number;
  incomplete_count: number;
  api_reported_total: number | null;
  locally_calculated_total: number | null;
  difference: number | null;
  requests?: ReconciliationRequestRow[];
}

export interface PricingSpec {
  provider: string;
  model_name: string;
  model_role: "embedding" | "generator";
  pricing_tier: string;
  input_price_per_1m: number | null;
  output_price_per_1m: number | null;
  reasoning_pricing_treatment:
    | "output_rate"
    | "included_in_output"
    | "not_applicable"
    | "unknown";
  cached_input_price_per_1m: number | null;
  effective_date: string;
  currency: string;
}

export interface SummaryMetrics {
  total_runs: number;
  total_user_queries?: number;
  total_conversations?: number | null;
  total_successful_requests?: number;
  total_failed_requests?: number;
  llm_runs?: number;
  throughput_per_hour?: number;
  latency_min_ms?: number;
  latency_p50_ms: number;
  latency_p95_ms: number;
  latency_p99_ms?: number | null;
  latency_max_ms?: number;
  avg_latency_ms: number;
  embedding_tokens: number | null;
  embedding_metadata_complete?: boolean;
  embedding_missing_count?: number;
  avg_embedding_tokens_per_query?: number | null;
  prompt_tokens: number;
  output_tokens: number;
  reasoning_tokens: number | null;
  reasoning_missing_count?: number;
  gemini_output_tokens?: number | null;
  total_tokens: number;
  total_generator_tokens?: number;
  tool_use_prompt_tokens?: number | null;
  cached_content_tokens?: number | null;
  input_tokens_by_modality?: Record<string, number> | null;
  output_tokens_by_modality?: Record<string, number> | null;
  combined_input_tokens?: number | null;
  combined_total_tokens?: number | null;
  total_rag_tokens?: number | null;
  embedding_calls?: number;
  total_embedding_api_calls?: number;
  llm_calls?: number;
  total_generator_api_calls?: number;
  total_api_calls?: number;
  llm_retries?: number;
  avg_tokens_per_query: number;
  avg_generator_tokens_per_query?: number | null;
  avg_total_rag_tokens_per_query?: number | null;
  avg_tokens_per_llm_run?: number | null;
  reconciliation?: ReconciliationSummary;
  cost_status?: string;
  pricing_tier?: string;
  pricing_effective_dates?: string[];
  embedding_cost_usd?: number | null;
  non_cached_input_cost_usd?: number | null;
  cached_input_cost_usd?: number | null;
  generator_input_cost_usd?: number | null;
  generator_output_cost_usd?: number | null;
  estimated_cost_usd: number | null;
  paid_tier_embedding_cost_usd?: number | null;
  paid_tier_non_cached_input_cost_usd?: number | null;
  paid_tier_cached_input_cost_usd?: number | null;
  paid_tier_generator_input_cost_usd?: number | null;
  paid_tier_generator_output_cost_usd?: number | null;
  paid_tier_estimated_cost_usd?: number | null;
  verified_billing_cost_usd?: number | null;
  cost_per_1k_queries_usd: number | null;
  cost_per_query_usd?: number | null;
  cost_per_successful_query_usd?: number | null;
  error_count?: number;
  error_rate: number;
  success_rate?: number | null;
  retry_rate?: number | null;
  timeout_count?: number;
  error_categories?: Record<string, number>;
  stage_latency_summary?: Record<string, { avg_ms: number; samples: number }>;
  avg_model_ttft_ms?: number | null;
  p95_model_ttft_ms?: number | null;
  avg_inter_chunk_latency_ms?: number | null;
  p95_inter_chunk_latency_ms?: number | null;
  avg_embedding_latency_ms?: number | null;
  avg_vector_search_latency_ms?: number | null;
  exact_cache_hits?: number;
  semantic_cache_hits?: number;
  avg_cache_hit_latency_ms?: number | null;
  avg_cache_miss_latency_ms?: number | null;
  throughput_per_minute?: number;
  avg_generation_duration_ms?: number | null;
  streaming_samples?: number;
  guardrail_block_count: number;
  guardrail_block_rate: number;
  quota_blocked_count: number;
  cache_hits: number;
  cache_hit_rate: number;
  avg_best_score?: number | null;
  avg_similarity_score?: number | null;
  retrieval_score_distribution?: Array<{ label: string; count: number }>;
  chunk_score_distribution?: Array<{ label: string; count: number }>;
  chunk_score_sample_count?: number;
  retrieval_query_count?: number;
  retrieval_not_found_count?: number;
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
  avg_policy_correctness?: number | null;
  avg_citation_quality?: number | null;
  avg_safe_refusal?: number | null;
}

export interface UserBreakdownRow extends SummaryMetrics {
  user_hash: string;
}

export interface ModelBreakdownRow {
  model: string;
  role: string;
  pricing_tier?: string | null;
  pricing_available?: boolean;
  calls: number;
  input_tokens: number | null;
  output_tokens: number;
  reasoning_tokens: number | null;
  cached_content_tokens?: number | null;
  total_tokens: number | null;
  estimated_cost_usd: number | null;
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
  pinecone_namespace?: string;
  pinecone_index_host?: string | null;
  pinecone_index_configured?: boolean;
  semantic_cache_enabled?: boolean;
  semantic_cache_threshold?: number;
  context_score_gap?: number;
  max_context_chars?: number;
}

export interface RetrievalRun {
  run_id: string;
  request_id?: string;
  run_url?: string;
  timestamp: string;
  latency_ms: number;
  best_score?: number | null;
  avg_chunk_score?: number | null;
  raw_chunks?: number;
  kept_chunks?: number;
  raw_chunk_scores?: number[];
  kept_chunk_scores?: number[];
  context_pruned?: boolean;
  not_found_hit?: boolean;
  blocked_reason?: string | null;
  error?: boolean;
  error_type?: string | null;
  stage_timings_ms?: Record<string, number>;
  embedding_latency_ms?: number | null;
  vector_search_latency_ms?: number | null;
  generation_duration_ms?: number | null;
  cache_status?: string;
}

export interface RecentRun {
  run_id: string;
  request_id?: string;
  conversation_id?: string | null;
  run_url?: string;
  user_hash?: string;
  timestamp: string;
  latency_ms: number;
  best_score?: number | null;
  avg_chunk_score?: number | null;
  raw_chunk_scores?: number[];
  kept_chunk_scores?: number[];
  raw_chunks?: number;
  kept_chunks?: number;
  context_pruned?: boolean;
  not_found_hit?: boolean;
  blocked_reason?: string | null;
  stage_timings_ms?: Record<string, number>;
  embedding_latency_ms?: number | null;
  vector_search_latency_ms?: number | null;
  generation_duration_ms?: number | null;
  model_ttft_ms?: number | null;
  inter_chunk_avg_ms?: number | null;
  inter_chunk_p95_ms?: number | null;
  streaming_metadata_available?: boolean | null;
  error_type?: string | null;
  retry_count?: number;
  embedding_tokens?: number | null;
  prompt_tokens?: number | null;
  combined_input_tokens?: number | null;
  output_tokens?: number | null;
  reasoning_tokens?: number | null;
  gemini_output_tokens?: number | null;
  total_tokens: number | null;
  combined_total_tokens?: number | null;
  reconciliation_status?: string;
  embedding_calls?: number;
  llm_calls?: number;
  cache_status: string;
  model_used?: string;
  flags: string[];
  tags: string[];
  error: boolean;
  thumbs_score: number | null;
  faithfulness_score?: number | null;
  relevancy_score?: number | null;
  policy_correctness_score?: number | null;
  citation_quality_score?: number | null;
  safe_refusal_score?: number | null;
  estimated_cost_usd?: number | null;
  cost_status?: string;
  pricing_tier?: string;
}
export interface DailyUsagePoint {
  date: string;
  input_tokens: number;
  output_tokens: number;
  embedding_tokens: number;
  generator_tokens: number;
  total_rag_tokens: number;
  estimated_cost_usd: number;
  cost_complete: boolean;
  requests: number;
  embedding_cost_usd: number;
  generator_cost_usd: number;
}

export interface DailyPerformancePoint {
  date: string;
  requests: number;
  successful_requests: number;
  failed_requests: number;
  avg_latency_ms: number | null;
  p95_latency_ms: number | null;
  cache_hits: number;
  cache_hit_rate: number | null;
  retries: number;
}

export interface BudgetStatus {
  daily_limit_usd: number | null;
  monthly_limit_usd: number | null;
  today_spend_usd: number | null;
  today_cost_complete: boolean;
  today_requests?: number;
  daily_utilization: number | null;
  month_to_date_spend_usd?: number | null;
  month_to_date_cost_complete?: boolean;
  month_to_date_utilization?: number | null;
  projected_monthly_usd: number | null;
  monthly_utilization: number | null;
  warning: boolean;
  projection_basis_days: number;
  period_comparison: { current_period_cost_usd: number; previous_period_cost_usd: number; change_percent: number | null; current_days: number; previous_days: number };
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
  pricing_catalog?: Record<string, PricingSpec>;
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
  daily_usage?: DailyUsagePoint[];
  daily_performance?: DailyPerformancePoint[];
  budget?: BudgetStatus;
  experiments: Record<string, SummaryMetrics>;
  recent_runs: RecentRun[];
  retrieval_runs?: RetrievalRun[];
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
