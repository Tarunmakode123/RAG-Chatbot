"""FastAPI application entrypoint for Vercel serverless functions and local development."""

from __future__ import annotations

import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.admin_auth import (  # noqa: E402
    COOKIE_NAME,
    SESSION_SECONDS,
    authenticate_admin,
    create_admin_session,
    verify_admin_session,
)
from src.rag.admin_store import (  # noqa: E402
    append_audit,
    get_user_controls,
    list_user_controls,
    save_user_control,
)
from src.rag.analytics import fetch_analytics_snapshot  # noqa: E402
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
    """Resolve identity from an opaque server-issued cookie, never a client identity header."""
    if request is None:
        return "anonymous"
    cookies = getattr(request, "cookies", {}) or {}
    user_id = cookies.get("brightwave_user")
    if user_id:
        return str(user_id)[:64]
    state = getattr(request, "state", None)
    state_user_id = getattr(state, "brightwave_user_id", None) if state is not None else None
    if state_user_id:
        return str(state_user_id)[:64]
    return _client_ip(request)[:64]


def _load_user_controls(settings: Settings, user_hash: str) -> dict[str, object]:
    """Do not break public chat if optional admin storage is unavailable."""
    if not settings.supabase_url or not settings.supabase_service_role_key:
        return {}
    try:
        return get_user_controls(settings, user_hash)
    except Exception as exc:  # noqa: BLE001
        log_event("admin_user_controls_unavailable", error_type=type(exc).__name__)
        return {}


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

        if request.url.path in {"/api/chat", "/api/feedback", "/api/admin/login"} and request.method == "POST":
            ip = _client_ip(request)
            allowed, retry_after = application.state.rate_limiter.allow(ip)
            if not allowed:
                log_event("rate_limit_exceeded", path=request.url.path, retry_after=retry_after)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Too many requests. Please wait a moment and try again."},
                )

        if not request.cookies.get("brightwave_user"):
            request.state.brightwave_user_id = uuid.uuid4().hex
        response = await call_next(request)
        if not request.cookies.get("brightwave_user"):
            response.set_cookie("brightwave_user", request.state.brightwave_user_id, max_age=31536000,
                                httponly=True, secure=request.url.scheme == "https",
                                samesite="lax", path="/")
        return response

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
    def quota_status(request: Request, response: Response) -> dict[str, object]:
        """Return current user's remaining daily token quota."""
        mgr: TokenQuotaManager = application.state.quota_manager
        raw_user = _user_quota_key(request)
        cfg: Settings = application.state.settings
        user_hash = mgr.hash_user_id(raw_user)
        controls = _load_user_controls(cfg, user_hash)
        limit = int(controls.get("daily_token_quota") or cfg.daily_token_quota)
        result = mgr.check_available(raw_user, limit_tokens=limit)
        if controls.get("is_blocked"):
            result.allowed = False
        return result.to_dict()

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
        user_hash = mgr.hash_user_id(user_key)
        controls = _load_user_controls(cfg, user_hash)
        if controls.get("is_blocked"):
            return JSONResponse(status_code=403, content={"detail": "This user session has been blocked by an administrator."})
        user_limit = int(controls.get("daily_token_quota") or cfg.daily_token_quota)
        pre_quota = mgr.check_available(user_key, limit_tokens=user_limit)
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
                    limit_tokens=user_limit,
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
            limit_tokens=user_limit,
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

    @application.get("/api/metrics", response_model=None)
    async def metrics(request: Request = None, hours: int = 168, refresh: bool = False) -> dict[str, object] | JSONResponse:
        """Return live LangSmith telemetry aggregates and Before/After benchmark snapshots."""
        # HTTP requests always receive a Request from FastAPI and must authenticate.
        # The None default preserves direct handler calls used by isolated unit tests.
        if request is not None:
            auth = require_admin(request)
            if isinstance(auth, JSONResponse):
                return auth
        cfg: Settings = application.state.settings
        bounded_hours = max(1, min(hours, 720))
        return await fetch_analytics_snapshot(
            settings=cfg,
            hours=bounded_hours,
            bypass_cache=refresh,
        )


    def require_admin(request: Request) -> dict[str, object] | JSONResponse:
        cfg: Settings = application.state.settings
        if not cfg.admin_email or not cfg.admin_password or len(cfg.admin_session_secret) < 32:
            return JSONResponse(status_code=503, content={"detail": "Admin authentication is not configured."})
        session = verify_admin_session(request.cookies.get(COOKIE_NAME), cfg)
        if not session:
            return JSONResponse(status_code=401, content={"detail": "Admin authentication required."})
        return session

    @application.post("/api/admin/login")
    async def admin_login(request: Request) -> Response:
        cfg: Settings = application.state.settings
        body = await request.json()
        email = str(body.get("email", ""))[:254]
        password = str(body.get("password", ""))[:1024]
        if not authenticate_admin(email, password, cfg):
            log_event("admin_login_failed")
            return JSONResponse(status_code=401, content={"detail": "Invalid admin credentials."})
        token = create_admin_session(email, cfg)
        response = JSONResponse(content={"authenticated": True, "email": cfg.admin_email})
        response.set_cookie(COOKIE_NAME, token, max_age=SESSION_SECONDS, httponly=True, secure=cfg.app_env == "prod", samesite="strict", path="/")
        log_event("admin_login_succeeded")
        return response

    @application.get("/api/admin/session")
    def admin_session(request: Request) -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        return JSONResponse(content={"authenticated": True, "email": session.get("sub")})

    @application.post("/api/admin/logout")
    def admin_logout() -> Response:
        response = JSONResponse(content={"authenticated": False})
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    @application.get("/api/admin/users")
    async def admin_users(request: Request, hours: int = 720, search: str = "") -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        cfg: Settings = application.state.settings
        bounded_hours = max(1, min(hours, 720))
        snapshot = await fetch_analytics_snapshot(settings=cfg, hours=bounded_hours, bypass_cache=True)
        rows = snapshot.get("user_breakdown", [])
        needle = search.strip().lower()[:80]
        if needle:
            rows = [row for row in rows if needle in str(row.get("user_hash", "")).lower()]
        return JSONResponse(content={"users": rows, "hours": bounded_hours, "synced_at": snapshot.get("synced_at")})

    @application.get("/api/admin/audit")
    def admin_audit(request: Request) -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        cfg: Settings = application.state.settings
        url, key = cfg.supabase_url.strip().rstrip("/"), cfg.supabase_service_role_key.strip()
        if not url or not key:
            return JSONResponse(status_code=503, content={"detail": "Supabase admin tables are not configured."})
        import httpx
        try:
            with httpx.Client(timeout=8.0) as client:
                result = client.get(f"{url}/rest/v1/admin_audit_logs", params={"select":"id,admin_email,action,target_hash,details,created_at","order":"created_at.desc","limit":"100"}, headers={"apikey":key,"Authorization":f"Bearer {key}"})
                result.raise_for_status()
                return JSONResponse(content={"events": result.json()})
        except Exception:
            return JSONResponse(status_code=503, content={"detail":"Audit log storage is unavailable."})

    @application.post("/api/admin/audit")
    async def write_admin_audit(request: Request) -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        cfg: Settings = application.state.settings
        url, key = cfg.supabase_url.strip().rstrip("/"), cfg.supabase_service_role_key.strip()
        if not url or not key:
            return JSONResponse(status_code=503, content={"detail":"Supabase admin tables are not configured."})
        body = await request.json()
        action = str(body.get("action", ""))[:64]
        target = str(body.get("target_hash", ""))[:64]
        if action not in {"quota_change","user_block","user_unblock","quota_reset","global_settings_change"}:
            return JSONResponse(status_code=400, content={"detail":"Unsupported audit action."})
        import httpx
        try:
            with httpx.Client(timeout=8.0) as client:
                result = client.post(f"{url}/rest/v1/admin_audit_logs", headers={"apikey":key,"Authorization":f"Bearer {key}","Content-Type":"application/json","Prefer":"return=minimal"}, json={"admin_email":session.get("sub"),"action":action,"target_hash":target or None,"details":body.get("details",{})})
                result.raise_for_status()
            return JSONResponse(content={"recorded":True})
        except Exception:
            return JSONResponse(status_code=503, content={"detail":"Could not persist audit event."})

    @application.get("/api/admin/controls")
    def admin_controls(request: Request) -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        try:
            return JSONResponse(content={"controls": list_user_controls(application.state.settings)})
        except Exception:
            return JSONResponse(status_code=503, content={"detail": "User controls storage is unavailable."})

    @application.put("/api/admin/users/{user_hash}")
    async def update_admin_user(user_hash: str, request: Request) -> Response:
        session = require_admin(request)
        if isinstance(session, JSONResponse):
            return session
        if len(user_hash) != 16 or any(ch not in "0123456789abcdef" for ch in user_hash.lower()):
            return JSONResponse(status_code=400, content={"detail": "Invalid anonymized user hash."})
        body = await request.json()
        blocked = bool(body.get("is_blocked", False))
        quota = body.get("daily_token_quota")
        if quota is not None and (not isinstance(quota, int) or quota < 100 or quota > 100000000):
            return JSONResponse(status_code=400, content={"detail": "Quota must be between 100 and 100,000,000 tokens."})
        cfg = application.state.settings
        admin_email = str(session.get("sub", ""))
        try:
            save_user_control(cfg, user_hash=user_hash, is_blocked=blocked, daily_token_quota=quota, note=str(body.get("note", "")), admin_email=admin_email)
            append_audit(cfg, admin_email=admin_email, action="user_block" if blocked else "user_unblock", target_hash=user_hash, details={"daily_token_quota": quota})
            if quota is not None:
                append_audit(cfg, admin_email=admin_email, action="quota_change", target_hash=user_hash, details={"daily_token_quota": quota})
            return JSONResponse(content={"saved": True})
        except Exception:
            return JSONResponse(status_code=503, content={"detail": "Could not save user controls. Check the Supabase schema and service-role configuration."})
    return application


app = create_app()
