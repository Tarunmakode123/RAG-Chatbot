"""Structured JSON logging and LangSmith privacy-safe tracing utilities."""

from __future__ import annotations

import json
import logging
import os
import sys
from functools import lru_cache
from typing import Any

from src.rag.config import Settings, get_settings
from src.rag.guardrails import redact_pii_in_data

_SENSITIVE_KEY_FRAGMENTS = (
    "api_key",
    "access_token",
    "auth_token",
    "refresh_token",
    "bearer_token",
    "vercel_token",
    "secret",
    "password",
    "authorization",
)
_SAFE_TOKEN_TELEMETRY_KEYS = {
    "token_usage",
    "prompt_tokens",
    "output_tokens",
    "reasoning_tokens",
    "thinking_tokens",
    "gemini_output_tokens",
    "completion_tokens",
    "total_tokens",
    "tool_use_prompt_tokens",
    "cached_content_tokens",
    "prompt_tokens_details",
    "candidates_tokens_details",
    "raw_usage_metadata",
    "usage_metadata",
    "remaining_tokens",
    "used_tokens",
    "limit_tokens",
    "embedding_calls",
    "embedding_tokens",
    "token_source",
    "llm_calls",
    "llm_retries",
    "embedding_chars",
    "api_usage_records",
    "request_id",
    "conversation_id",
}


def _strip_secrets(obj: Any) -> Any:
    """Recursively mask secret-looking dictionary keys before logging."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for key, value in obj.items():
            key_lower = str(key).lower()
            if key_lower not in _SAFE_TOKEN_TELEMETRY_KEYS and any(
                frag in key_lower for frag in _SENSITIVE_KEY_FRAGMENTS
            ):
                cleaned[key] = "[REDACTED_SECRET]"
            else:
                cleaned[key] = _strip_secrets(value)
        return cleaned
    if isinstance(obj, list):
        return [_strip_secrets(item) for item in obj]
    return obj


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON with PII and secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_pii_in_data(record.getMessage()),
        }
        extra_data = getattr(record, "structured_data", None)
        if isinstance(extra_data, dict):
            payload.update(redact_pii_in_data(_strip_secrets(extra_data)))
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root/package JSON logger safely without duplicating handlers."""
    logger = logging.getLogger("brightwave")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def log_event(event: str, **fields: Any) -> None:
    """Emit a structured JSON event log with automatic PII and secret scrubbing."""
    logger = configure_logging()
    logger.info(event, extra={"structured_data": {"event": event, **fields}})


def sanitize_langsmith_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """LangSmith hide/process hook: scrub raw PII and secret keys before trace upload."""
    sanitized = redact_pii_in_data(_strip_secrets(payload))
    return sanitized if isinstance(sanitized, dict) else {"value": sanitized}


def configure_langsmith_env(settings: Settings | None = None) -> None:
    """Sync LangSmith environment variables from Settings for LangGraph/LangSmith SDK."""
    cfg = settings or get_settings()
    if cfg.langsmith_tracing and cfg.langsmith_api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = cfg.langsmith_api_key
        os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    else:
        os.environ["LANGSMITH_TRACING"] = "false"


@lru_cache(maxsize=2)
def _cached_langsmith_client(api_key: str) -> Any:
    """Return a cached LangSmith Client configured with PII-redacting privacy hooks."""
    from langsmith import Client

    return Client(
        api_key=api_key,
        anonymizer=sanitize_langsmith_payload,
        hide_inputs=sanitize_langsmith_payload,
        hide_outputs=sanitize_langsmith_payload,
    )


def get_langsmith_client(settings: Settings | None = None) -> Any | None:
    """Return configured LangSmith Client when tracing/API key is enabled, else None."""
    cfg = settings or get_settings()
    if not cfg.langsmith_api_key:
        return None
    return _cached_langsmith_client(cfg.langsmith_api_key)


def flush_langsmith(client: Any | None = None) -> None:
    """Flush queued LangSmith traces before a serverless handler exits."""
    if client is not None and hasattr(client, "flush"):
        try:
            client.flush()
        except Exception:  # noqa: BLE001 - telemetry flush must never crash responses
            pass

    try:
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()
    except Exception:  # noqa: BLE001
        pass


@lru_cache(maxsize=32)
def _cached_langsmith_project_id(api_key: str, project_name: str) -> str:
    """Resolve and cache the LangSmith project UUID for a project name."""
    client = _cached_langsmith_client(api_key)
    project = client.read_project(project_name=project_name)
    project_id = str(getattr(project, "id", "") or "")
    if not project_id:
        raise RuntimeError(f"LangSmith project {project_name!r} did not return an ID.")
    return project_id


def get_langsmith_project_id(settings: Settings | None = None) -> str | None:
    """Resolve the configured LangSmith project UUID (session_id) without exposing secrets."""
    cfg = settings or get_settings()
    if not cfg.langsmith_api_key or not cfg.langsmith_project.strip():
        return None
    return _cached_langsmith_project_id(cfg.langsmith_api_key, cfg.langsmith_project.strip())


def create_langsmith_run_feedback(
    *,
    run_id: str,
    key: str,
    score: int | float,
    comment: str | None = None,
    settings: Settings | None = None,
    session_id: str | None = None,
    start_time: Any | None = None,
) -> bool:
    """Create run-level LangSmith feedback using the owning project's required session UUID."""
    client = get_langsmith_client(settings)
    if client is None:
        log_event("langsmith_feedback_skipped", run_id=run_id, key=key, reason="client_unavailable")
        return False

    try:
        project_id = session_id or get_langsmith_project_id(settings)
        if not project_id:
            log_event("langsmith_feedback_failed", run_id=run_id, key=key, reason="project_id_unavailable")
            return False

        clean_comment = redact_pii_in_data(comment) if comment else None
        feedback = {
            "run_id": run_id,
            "session_id": project_id,
            "key": key,
            "score": score,
            "comment": clean_comment,
        }
        if start_time is not None:
            feedback["start_time"] = start_time
        created = client.create_feedback(**feedback)
        feedback_id = str(getattr(created, "id", "") or "")
        flush_langsmith(client)
        log_event(
            "langsmith_feedback_submitted",
            run_id=run_id,
            key=key,
            feedback_id=feedback_id or None,
        )
        return True
    except Exception as exc:  # noqa: BLE001 - telemetry failures must not crash user requests
        log_event(
            "langsmith_feedback_failed",
            run_id=run_id,
            key=key,
            error_type=type(exc).__name__,
        )
        return False


def submit_langsmith_feedback(
    *,
    run_id: str,
    score: int,
    comment: str | None = None,
    settings: Settings | None = None,
) -> bool:
    """Attach thumbs-up/down feedback (1/0) to a LangSmith run."""
    return create_langsmith_run_feedback(
        run_id=run_id,
        key="user_thumbs",
        score=score,
        comment=comment,
        settings=settings,
    )
