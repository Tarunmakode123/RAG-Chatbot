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
