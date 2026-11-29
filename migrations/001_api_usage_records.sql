-- Non-destructive migration for persistent AI API token usage and cost accounting.
-- Do NOT execute automatically against production without review.

CREATE TABLE IF NOT EXISTS model_pricing_rates (
    id BIGSERIAL PRIMARY KEY,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_role TEXT NOT NULL CHECK (model_role IN ('embedding', 'generator')),
    pricing_tier TEXT NOT NULL DEFAULT 'standard',
    input_price_per_1m NUMERIC(12, 6),
    output_price_per_1m NUMERIC(12, 6),
    reasoning_pricing_treatment TEXT NOT NULL CHECK (
        reasoning_pricing_treatment IN ('output_rate', 'included_in_output', 'not_applicable', 'unknown')
    ),
    cached_input_price_per_1m NUMERIC(12, 6),
    effective_date DATE NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (provider, model_name, pricing_tier, effective_date)
);

CREATE TABLE IF NOT EXISTS api_usage_records (
    id BIGSERIAL PRIMARY KEY,
    request_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    conversation_id TEXT,
    provider TEXT NOT NULL DEFAULT 'google',
    model TEXT NOT NULL,
    api_call_type TEXT NOT NULL CHECK (api_call_type IN ('embedding', 'generator')),
    attempt_number INTEGER NOT NULL DEFAULT 1,
    request_status TEXT NOT NULL CHECK (request_status IN ('success', 'error', 'retried')),

    -- Exact Gemini API usageMetadata normalized fields (NULL when unavailable; never fabricated)
    prompt_tokens INTEGER,
    visible_output_tokens INTEGER,
    reasoning_tokens INTEGER,
    api_reported_total_tokens INTEGER,
    tool_use_prompt_tokens INTEGER,
    cached_content_tokens INTEGER,
    embedding_tokens INTEGER,
    token_source TEXT,
    input_tokens_by_modality JSONB,
    output_tokens_by_modality JSONB,
    raw_usage_metadata JSONB,

    -- Token reconciliation (generator requests only)
    locally_calculated_total_tokens INTEGER,
    reconciliation_diff INTEGER,
    reconciliation_status TEXT NOT NULL DEFAULT 'incomplete_metadata' CHECK (
        reconciliation_status IN ('matched', 'mismatched', 'incomplete_metadata', 'not_applicable')
    ),

    -- Cost accounting
    pricing_tier TEXT,
    currency TEXT DEFAULT 'USD',
    estimated_cost_usd NUMERIC(14, 8),
    verified_billing_cost_usd NUMERIC(14, 8),
    cost_status TEXT NOT NULL DEFAULT 'pricing_unavailable',
    sync_source TEXT NOT NULL DEFAULT 'langsmith',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    -- Deduplication guard preventing Gemini + LangSmith sync from double-counting
    CONSTRAINT uq_api_usage_dedup UNIQUE (provider, request_id, api_call_type, attempt_number)
);

CREATE INDEX IF NOT EXISTS idx_api_usage_records_user_time
    ON api_usage_records (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_api_usage_records_conversation
    ON api_usage_records (conversation_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_api_usage_records_request
    ON api_usage_records (request_id);
