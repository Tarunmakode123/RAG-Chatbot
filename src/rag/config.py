"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.rag.pricing import normalize_pricing_tier

_PLACEHOLDER_PREFIXES = ("your-", "changeme", "placeholder", "https://your-")


class Settings(BaseSettings):
    """Runtime settings for ingestion, Pinecone retrieval, LangGraph pipeline, and API."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Google Gemini API
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="", alias="GEMINI_MODEL")
    gemini_embed_model: str = Field(default="", alias="GEMINI_EMBED_MODEL")

    # Pinecone Serverless Vector DB
    pinecone_api_key: str = Field(default="", alias="PINECONE_API_KEY")
    pinecone_index_host: str = Field(default="", alias="PINECONE_INDEX_HOST")
    pinecone_namespace: str = Field(default="brightwave-policies", alias="PINECONE_NAMESPACE")

    # Ingestion & retrieval
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE", ge=100, le=4000)
    chunk_overlap: int = Field(default=150, alias="CHUNK_OVERLAP", ge=0, le=2000)
    top_k: int = Field(default=6, alias="TOP_K", ge=1, le=20)
    max_context_chunks: int = Field(default=3, alias="MAX_CONTEXT_CHUNKS", ge=1, le=10)
    context_score_gap: float = Field(default=0.08, alias="CONTEXT_SCORE_GAP", ge=0.01, le=1.0)
    max_context_chars: int = Field(default=1600, alias="MAX_CONTEXT_CHARS", ge=400, le=8000)
    similarity_threshold: float = Field(default=0.62, alias="SIMILARITY_THRESHOLD", ge=0.0, le=1.0)
    docs_dir: Path = Field(default=Path("data/docs"), alias="DOCS_DIR")

    # Token quotas & semantic caching
    daily_token_quota: int = Field(default=15000, alias="DAILY_TOKEN_QUOTA", ge=100)
    upstash_redis_rest_url: str = Field(default="", alias="UPSTASH_REDIS_REST_URL")
    upstash_redis_rest_token: str = Field(default="", alias="UPSTASH_REDIS_REST_TOKEN")
    enable_semantic_cache: bool = Field(default=True, alias="ENABLE_SEMANTIC_CACHE")
    semantic_cache_threshold: float = Field(
        default=0.95, alias="SEMANTIC_CACHE_THRESHOLD", ge=0.5, le=1.0
    )
    cache_version: str = Field(default="v2", alias="CACHE_VERSION")
    gemini_fast_model: str = Field(default="", alias="GEMINI_FAST_MODEL")

    # Runtime, CORS & security
    app_env: str = Field(default="dev", alias="APP_ENV")
    allowed_origins: str = Field(default="http://localhost:3000", alias="ALLOWED_ORIGINS")
    rate_limit_per_minute: int = Field(default=20, alias="RATE_LIMIT_PER_MINUTE", ge=1)
    max_input_chars: int = Field(default=1000, alias="MAX_INPUT_CHARS", ge=50)
    max_request_bytes: int = Field(default=16384, alias="MAX_REQUEST_BYTES", ge=1024)

    # Guardrails
    enable_llm_injection_check: bool = Field(default=False, alias="ENABLE_LLM_INJECTION_CHECK")
    enable_groundedness_check: bool = Field(default=False, alias="ENABLE_GROUNDEDNESS_CHECK")
    enable_selective_groundedness: bool = Field(
        default=False, alias="ENABLE_SELECTIVE_GROUNDEDNESS"
    )

    # Optional durable usage persistence (Supabase PostgREST; service key is server-only)
    supabase_url: str = Field(default="", alias="SUPABASE_URL")
    supabase_service_role_key: str = Field(default="", alias="SUPABASE_SERVICE_ROLE_KEY")

    # Admin dashboard authentication (server-side only)
    admin_email: str = Field(default="", alias="ADMIN_EMAIL")
    admin_password: str = Field(default="", alias="ADMIN_PASSWORD")
    admin_session_secret: str = Field(default="", alias="ADMIN_SESSION_SECRET")

    # LangSmith observability & cost estimation
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_project: str = Field(default="brightwave-rag-dev", alias="LANGSMITH_PROJECT")
    gemini_pricing_tier: str = Field(default="free", alias="GEMINI_PRICING_TIER")
    gemini_input_cost_per_1m: float | None = Field(default=None, alias="GEMINI_INPUT_COST_PER_1M")
    gemini_output_cost_per_1m: float | None = Field(default=None, alias="GEMINI_OUTPUT_COST_PER_1M")
    gemini_cached_input_cost_per_1m: float | None = Field(
        default=None, alias="GEMINI_CACHED_INPUT_COST_PER_1M"
    )
    gemini_embed_cost_per_1m: float | None = Field(default=None, alias="GEMINI_EMBED_COST_PER_1M")
    daily_cost_budget_usd: float | None = Field(default=None, alias="DAILY_COST_BUDGET_USD", gt=0)
    monthly_cost_budget_usd: float | None = Field(default=None, alias="MONTHLY_COST_BUDGET_USD", gt=0)

    @field_validator("gemini_pricing_tier", mode="before")
    @classmethod
    def _validate_pricing_tier(cls, value: str | None) -> str:
        tier = normalize_pricing_tier(value)
        if tier not in {"free", "standard"}:
            raise ValueError(
                f"Unsupported GEMINI_PRICING_TIER={value!r}. Expected 'free' or 'standard'."
            )
        return tier

    @property
    def cors_origins_list(self) -> list[str]:
        """Return parsed list of allowed CORS origins."""
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]

    @staticmethod
    def _is_unset_or_placeholder(value: str) -> bool:
        stripped = value.strip()
        return not stripped or stripped.lower().startswith(_PLACEHOLDER_PREFIXES)

    def require_api_key(self) -> str:
        """Return GOOGLE_API_KEY or raise a clear configuration error."""
        if self._is_unset_or_placeholder(self.google_api_key):
            raise ValueError(
                "GOOGLE_API_KEY is not configured. Set it in .env or environment variables."
            )
        return self.google_api_key.strip()

    def require_embed_model(self) -> str:
        """Return GEMINI_EMBED_MODEL or raise a clear configuration error."""
        if self._is_unset_or_placeholder(self.gemini_embed_model):
            raise ValueError(
                "GEMINI_EMBED_MODEL is not configured. Set it in .env or environment variables."
            )
        return self.gemini_embed_model.strip()

    def require_llm_model(self) -> str:
        """Return GEMINI_MODEL or raise a clear configuration error."""
        if self._is_unset_or_placeholder(self.gemini_model):
            raise ValueError(
                "GEMINI_MODEL is not configured. Set it in .env or environment variables."
            )
        return self.gemini_model.strip()

    def require_pinecone_config(self) -> tuple[str, str]:
        """Return (PINECONE_API_KEY, normalized PINECONE_INDEX_HOST) or raise ValueError."""
        if self._is_unset_or_placeholder(self.pinecone_api_key):
            raise ValueError(
                "PINECONE_API_KEY is not configured. Set it in .env or environment variables."
            )
        if self._is_unset_or_placeholder(self.pinecone_index_host):
            raise ValueError(
                "PINECONE_INDEX_HOST is not configured. Set it in .env or environment variables."
            )
        host = self.pinecone_index_host.strip().rstrip("/")
        if not host.startswith("https://"):
            host = f"https://{host}"
        return self.pinecone_api_key.strip(), host


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
