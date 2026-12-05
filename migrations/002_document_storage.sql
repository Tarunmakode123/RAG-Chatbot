-- Phase 1 / Feature 1: private document storage and metadata registry.
-- Review before applying to the connected Supabase production project.
-- The API uses the server-only service role; no anon/authenticated access is granted.

INSERT INTO storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
VALUES (
    'rag-documents',
    'rag-documents',
    FALSE,
    52428800,
    ARRAY[
        'application/pdf',
        'application/msword',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'application/vnd.ms-excel',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        'text/plain',
        'text/markdown',
        'text/csv'
    ]::text[]
)
ON CONFLICT (id) DO UPDATE
SET
    public = FALSE,
    file_size_limit = EXCLUDED.file_size_limit,
    allowed_mime_types = EXCLUDED.allowed_mime_types;

CREATE TABLE IF NOT EXISTS public.rag_documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    original_filename TEXT NOT NULL CHECK (length(trim(original_filename)) BETWEEN 1 AND 255),
    storage_path TEXT NOT NULL UNIQUE,
    mime_type TEXT NOT NULL,
    size_bytes BIGINT NOT NULL CHECK (size_bytes > 0 AND size_bytes <= 52428800),
    checksum_sha256 TEXT UNIQUE CHECK (
        checksum_sha256 IS NULL OR checksum_sha256 ~ '^[a-f0-9]{64}$'
    ),
    status TEXT NOT NULL DEFAULT 'uploaded' CHECK (
        status IN ('uploaded', 'queued', 'processing', 'indexed', 'failed', 'deleting')
    ),
    page_count INTEGER CHECK (page_count IS NULL OR page_count >= 0),
    chunk_count INTEGER CHECK (chunk_count IS NULL OR chunk_count >= 0),
    error_message TEXT,
    uploaded_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_documents_created_at
    ON public.rag_documents (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_rag_documents_status_created
    ON public.rag_documents (status, created_at DESC);

ALTER TABLE public.rag_documents ENABLE ROW LEVEL SECURITY;

-- Only the trusted server-side service role may access document metadata.
REVOKE ALL ON TABLE public.rag_documents FROM anon, authenticated;
GRANT ALL ON TABLE public.rag_documents TO service_role;

-- No storage.objects policies are added for anon/authenticated. The bucket is
-- private and server-side Storage operations use the service role key.
