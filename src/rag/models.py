"""Pydantic data models for ingestion, vector index, retrieval, guardrails, and API."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class PageText(BaseModel):
    """Extracted text content for a single PDF page."""

    source_file: str = Field(description="PDF filename (basename)")
    page: int = Field(ge=1, description="1-based page number")
    text: str = Field(description="Cleaned extracted text of the page")


class DocumentChunk(BaseModel):
    """A text chunk derived from a single PDF page."""

    chunk_id: str = Field(description="Deterministic identifier: <file>::p<page>::c<idx>")
    source_file: str = Field(description="Originating PDF filename")
    page: int = Field(ge=1, description="1-based page number")
    chunk_index: int = Field(ge=0, description="0-based chunk index within the page")
    text: str = Field(min_length=1, description="Chunk text")


class IndexedChunk(DocumentChunk):
    """A document chunk paired with its precomputed embedding vector."""

    embedding: list[float] = Field(description="Dense embedding vector")


class IndexMetadata(BaseModel):
    """Metadata describing how data/index.json was built."""

    embed_model: str = Field(description="Embedding model identifier used at ingestion time")
    chunk_size: int = Field(ge=1, description="Maximum characters per chunk")
    chunk_overlap: int = Field(ge=0, description="Character overlap between adjacent chunks")
    total_chunks: int = Field(ge=0, description="Number of chunks stored in the index")
    source_files: list[str] = Field(default_factory=list, description="Sorted PDF filenames included")
    created_at: str = Field(description="UTC ISO-8601 timestamp when the index was built")


class VectorIndex(BaseModel):
    """Serializable vector index stored in data/index.json."""

    metadata: IndexMetadata
    chunks: list[IndexedChunk] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """A retrieved document chunk paired with its cosine similarity score."""

    chunk_id: str
    source_file: str
    page: int = Field(ge=1)
    text: str
    score: float


class ChatTurn(BaseModel):
    """Single conversation turn supplied by the stateless client."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class SourceCitation(BaseModel):
    """Source citation returned to the frontend for display and snippet expansion."""

    chunk_id: str
    file: str
    page: int = Field(ge=1)
    snippet: str
    score: float


class GeneratedAnswer(BaseModel):
    """Structured LLM answer validated via Pydantic."""

    answer: str = Field(min_length=1)
    found_in_context: bool = Field(
        default=True,
        description="False when the context does not contain the answer.",
    )


class InjectionClassification(BaseModel):
    """Structured output for optional LLM prompt-injection classifier."""

    is_injection: bool
    reason: str = ""


class GroundednessCheck(BaseModel):
    """Structured output for optional LLM groundedness verification."""

    is_grounded: bool
    reason: str = ""


class ChatRequest(BaseModel):
    """Request payload for POST /api/chat."""

    question: str = Field(min_length=1)
    history: list[ChatTurn] = Field(default_factory=list, max_length=8)
    conversation_id: str | None = Field(default=None, max_length=128)


class ChatResponse(BaseModel):
    """Response payload for POST /api/chat."""

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    run_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FeedbackRequest(BaseModel):
    """Request payload for POST /api/feedback."""

    run_id: str = Field(min_length=1)
    score: int = Field(ge=0, le=1, description="1 for thumbs up, 0 for thumbs down")
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    """Response payload for POST /api/feedback."""

    status: str
    run_id: str
    score: int
