export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface SourceCitation {
  chunk_id: string;
  file: string;
  page: number;
  snippet: string;
  score: number;
}

export interface QuotaInfo {
  user_hash: string;
  limit_tokens: number;
  used_tokens: number;
  remaining_tokens: number;
  reset_in_seconds: number;
  allowed: boolean;
  generator_tokens_used?: number;
  embedding_tokens_used?: number | null;
  combined_rag_tokens_used?: number | null;
  embedding_metadata_complete?: boolean;
  quota_scope?: string;
  last_request_tokens?: {
    embedding_calls: number;
    generator_calls: number;
    embedding_tokens: number | null;
    generator_tokens: number | null;
    combined_rag_tokens: number | null;
    quota_tokens_deducted: number;
    embedding_metadata_available: boolean;
    generator_metadata_available: boolean;
    quota_scope: string;
  };
}

export interface ChatResponse {
  answer: string;
  sources: SourceCitation[];
  flags: string[];
  latency_ms: number;
  run_id: string | null;
  metadata?: {
    blocked_reason?: string | null;
    pii_found?: string[];
    token_usage?: Record<string, number>;
    cache_status?: string;
    model_used?: string;
    quota?: QuotaInfo;
  };
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceCitation[];
  flags?: string[];
  latencyMs?: number;
  runId?: string | null;
  feedbackScore?: 0 | 1 | null;
  isRefusal?: boolean;
  isError?: boolean;
}
