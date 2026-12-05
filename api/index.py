"""FastAPI application entrypoint for Vercel serverless functions and local development."""

from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.analytics import fetch_analytics_snapshot  # noqa: E402
from src.rag.documents_api import create_documents_router  # noqa: E402
from src.rag.config import Settings, get_settings  # noqa: E402
from src.rag.graph import run_pipeline  # noqa: E402
from src.rag.logging_utils import log_event, submit_langsmith_feedback  # noqa: E402
from src.rag.models import (  # noqa: E402
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from src.rag.quota import TokenQuotaManager  # noqa: E402
from src.rag.retriever import load_cached_retriever  # noqa: E402
from src.rag.usage_store import persist_api_usage_records  # noqa: E402


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter (stateless-friendly per instance)."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for the given client IP."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


def _client_ip(request: Request) -> str:
    """Extract client IP from X-Forwarded-For or socket peer address."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _user_quota_key(request: Request | None) -> str:
    """Resolve user quota key from X-User-Id header or client IP."""
    if request is None:
        return "anonymous"
    user_id = request.headers.get("x-user-id", "").strip()
    if user_id:
        return user_id[:128]
    return _client_ip(request)


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = custom_settings or get_settings()
    limiter = SlidingWindowRateLimiter(max_requests=settings.rate_limit_per_minute, window_seconds=60)
    quota_manager = TokenQuotaManager(
        daily_limit_tokens=settings.daily_token_quota,
        upstash_url=settings.upstash_redis_rest_url,
        upstash_token=settings.upstash_redis_rest_token,
    )

    application = FastAPI(
        title="Brightwave Help Assistant API",
        version="2.0.0",
        docs_url="/api/docs" if settings.app_env == "dev" else None,
        redoc_url=None,
    )

    application.state.settings = settings
    application.state.rate_limiter = limiter
    application.state.quota_manager = quota_manager
    application.state.retriever_override = None
    application.state.genai_client_override = None
    application.state.semantic_cache_override = None
    application.include_router(create_documents_router(settings))

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-User-Id"],
    )

    @application.middleware("http")
    async def enforce_request_limits(request: Request, call_next):
        cfg: Settings = application.state.settings

        if request.method in {"POST", "PUT", "PATCH"}:
            content_length = request.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > cfg.max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={"detail": "Request payload is too large."},
                )
            body = await request.body()
            if len(body) > cfg.max_request_bytes:
                return JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={"detail": "Request payload is too large."},
                )

        if request.url.path in {"/api/chat", "/api/feedback"} and request.method == "POST":
            ip = _client_ip(request)
            allowed, retry_after = application.state.rate_limiter.allow(ip)
            if not allowed:
                log_event("rate_limit_exceeded", path=request.url.path, retry_after=retry_after)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Too many requests. Please wait a moment and try again."},
                )

        return await call_next(request)

    @application.exception_handler(Exception)
    async def calm_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        log_event(
            "unhandled_api_error",
            path=request.url.path,
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Something went wrong while processing your request. Please try again."},
        )

    @application.get("/api/health")
    def health() -> dict[str, object]:
        """Health check reporting Pinecone index readiness without exposing sensitive config."""
        cfg: Settings = application.state.settings
        total_chunks = 0
        index_loaded = False
        try:
            retriever = application.state.retriever_override
            if retriever is None:
                pc_key, pc_host = cfg.require_pinecone_config()
                retriever = load_cached_retriever(pc_key, pc_host, cfg.pinecone_namespace)
            total_chunks = retriever.describe_stats()
            index_loaded = total_chunks > 0
        except Exception:  # noqa: BLE001 - health returns graceful readiness status
            index_loaded = False

        return {
            "status": "ok",
            "vector_db": "pinecone",
            "index_loaded": index_loaded,
            "total_chunks": total_chunks,
            "env": cfg.app_env,
        }

    @application.get("/api/quota")
    def quota_status(request: Request) -> dict[str, object]:
        """Return current user's remaining daily token quota."""
        mgr: TokenQuotaManager = application.state.quota_manager
        return mgr.check_available(_user_quota_key(request)).to_dict()

    @application.post("/api/chat", response_model=ChatResponse)
    def chat(
        payload: ChatRequest,
        request: Request,
        response: Response,
    ) -> ChatResponse | JSONResponse:
        """Execute stateless RAG pipeline with per-user token quota enforcement."""
        cfg: Settings = application.state.settings
        mgr: TokenQuotaManager = application.state.quota_manager
        user_key = _user_quota_key(request)

        pre_quota = mgr.check_available(user_key)
        if not pre_quota.allowed:
            log_event("token_quota_exceeded", user_hash=pre_quota.user_hash)
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                headers={
                    **pre_quota.to_headers(),
                    "Retry-After": str(pre_quota.reset_in_seconds),
                },
                content={
                    "detail": (
                        "Daily token quota reached for this browser session. "
                        "Please try again after reset."
                    ),
                    "quota": pre_quota.to_dict(),
                },
            )

        try:
            chat_response = run_pipeline(
                payload.question,
                history=payload.history,
                settings=cfg,
                retriever=application.state.retriever_override,
                genai_client=application.state.genai_client_override,
                semantic_cache=application.state.semantic_cache_override,
                user_hash=pre_quota.user_hash,
                conversation_id=payload.conversation_id,
            )
        except Exception as exc:
            partial_tele = getattr(exc, "_rag_telemetry", None)
            if isinstance(partial_tele, dict):
                records = partial_tele.get("api_usage_records") or []
                # Persist each completed provider attempt even when the overall RAG request fails.
                persist_api_usage_records(records, settings=cfg)
                mgr.consume_usage(
                    user_key,
                    api_usage_records=records,
                    token_usage=partial_tele.get("token_usage"),
                    request_id=partial_tele.get("request_id"),
                )
            raise

        # Best-effort storage must never turn a successful user request into an API failure.
        persist_api_usage_records(
            chat_response.metadata.get("api_usage_records") or [],
            settings=cfg,
        )

        post_quota = mgr.consume_usage(
            user_key,
            api_usage_records=chat_response.metadata.get("api_usage_records"),
            token_usage=chat_response.metadata.get("token_usage"),
            request_id=chat_response.metadata.get("request_id"),
        )
        chat_response.metadata["quota"] = post_quota.to_dict()

        if response is not None:
            for h_key, h_val in post_quota.to_headers().items():
                response.headers[h_key] = h_val

        log_event(
            "chat_completed",
            run_id=chat_response.run_id,
            flags=chat_response.flags,
            source_count=len(chat_response.sources),
            latency_ms=chat_response.latency_ms,
            cache_status=chat_response.metadata.get("cache_status"),
            quota_remaining=post_quota.remaining_tokens,
        )
        return chat_response

    @application.post("/api/feedback", response_model=FeedbackResponse)
    def feedback(payload: FeedbackRequest) -> FeedbackResponse:
        """Record thumbs up/down feedback on a LangSmith run and log structured telemetry."""
        cfg: Settings = application.state.settings
        sent = False
        try:
            sent = submit_langsmith_feedback(
                run_id=payload.run_id,
                score=payload.score,
                comment=payload.comment,
                settings=cfg,
            )
        except Exception as exc:  # noqa: BLE001
            log_event("feedback_langsmith_error", run_id=payload.run_id, error_type=type(exc).__name__)

        log_event(
            "user_feedback_recorded",
            run_id=payload.run_id,
            score=payload.score,
            langsmith_synced=sent,
        )
        return FeedbackResponse(
            status="recorded" if sent else "logged_locally",
            run_id=payload.run_id,
            score=payload.score,
        )

    @application.get("/api/metrics")
    async def metrics(hours: int = 168, refresh: bool = False) -> dict[str, object]:
        """Return live LangSmith telemetry aggregates and Before/After benchmark snapshots."""
        cfg: Settings = application.state.settings
        bounded_hours = max(1, min(hours, 720))
        return await fetch_analytics_snapshot(
            settings=cfg,
            hours=bounded_hours,
            bypass_cache=refresh,
        )

    return application


app = create_app()
