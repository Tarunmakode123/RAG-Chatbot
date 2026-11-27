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
