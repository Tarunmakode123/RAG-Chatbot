"""Best-effort durable persistence for per-attempt Gemini usage telemetry."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import httpx

from src.rag.config import Settings, get_settings

logger = logging.getLogger(__name__)


def _db_row(record: dict[str, Any]) -> dict[str, Any]:
    """Map normalized in-memory usage to the api_usage_records SQL schema."""
    tokens = record.get("normalized_tokens") or {}
    reconciliation = record.get("reconciliation") or {}
    api_type = record.get("api_call_type") or "generator"
    prompt = tokens.get("prompt_tokens")
    visible_output = tokens.get("output_tokens")
    reasoning = tokens.get("reasoning_tokens")
    api_total = tokens.get("total_tokens")
    embedding = tokens.get("embedding_tokens")
    local_total = None
    diff = None
    recon_status = "not_applicable" if api_type == "embedding" else "incomplete_metadata"
    if api_type == "generator":
        if all(v is not None for v in (prompt, visible_output, reasoning)):
            local_total = int(prompt) + int(visible_output) + int(reasoning)
            if api_total is not None:
                diff = int(api_total) - local_total
                recon_status = "matched" if diff == 0 else "mismatched"
        elif reconciliation.get("status") in {"matched", "mismatched"}:
            local_total = reconciliation.get("locally_calculated_total")
            diff = reconciliation.get("difference")
            recon_status = reconciliation["status"]
    raw = record.get("raw_usage_metadata")
    created_at = record.get("timestamp")
    if created_at:
        try:
            datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        except ValueError:
            created_at = None
    return {
        "request_id": str(record.get("request_id") or ""),
        "user_id": str(record.get("user_id") or "anonymous"),
        "conversation_id": record.get("conversation_id"),
        "provider": str(record.get("provider") or "google"),
        "model": str(record.get("model") or "unknown"),
        "api_call_type": api_type,
        "attempt_number": int(record.get("attempt_number") or 1),
        "request_status": str(record.get("request_status") or "success"),
        "prompt_tokens": prompt,
        "visible_output_tokens": visible_output,
        "reasoning_tokens": reasoning,
        "api_reported_total_tokens": api_total,
        "tool_use_prompt_tokens": tokens.get("tool_use_prompt_tokens"),
        "cached_content_tokens": tokens.get("cached_content_tokens"),
        "embedding_tokens": embedding,
        "token_source": tokens.get("token_source"),
        "input_tokens_by_modality": tokens.get("prompt_tokens_details"),
        "output_tokens_by_modality": tokens.get("candidates_tokens_details"),
        "raw_usage_metadata": raw or record.get("embedding_raw_usage_metadata"),
        "locally_calculated_total_tokens": local_total,
        "reconciliation_diff": diff,
        "reconciliation_status": recon_status,
        "pricing_tier": record.get("pricing_tier"),
        "currency": "USD",
        "estimated_cost_usd": record.get("estimated_cost_usd"),
        "verified_billing_cost_usd": record.get("verified_billing_cost_usd"),
        "cost_status": record.get("cost_status") or "pricing_unavailable",
        "sync_source": record.get("sync_source") or "gemini_sdk",
        **({"created_at": created_at} if created_at else {}),
    }


def persist_api_usage_records(records: list[dict[str, Any]] | None, *, settings: Settings | None = None, http_client: httpx.Client | None = None) -> int:
    """Upsert usage attempts into Supabase; return 0 when unconfigured or unavailable."""
    cfg = settings or get_settings()
    url = cfg.supabase_url.strip().rstrip("/")
    key = cfg.supabase_service_role_key.strip()
    if not url or not key or not records:
        return 0
    rows = [_db_row(r) for r in records if isinstance(r, dict) and r.get("request_id") and r.get("model") and r.get("api_call_type") in {"embedding", "generator"}]
    if not rows:
        return 0
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=5.0)
    try:
        response = client.post(
            f"{url}/rest/v1/api_usage_records",
            params={"on_conflict": "provider,request_id,api_call_type,attempt_number"},
            headers={"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Prefer": "resolution=merge-duplicates,return=minimal"},
            json=rows,
        )
        response.raise_for_status()
        return len(rows)
    except Exception as exc:  # noqa: BLE001 - analytics persistence must not break chat
        logger.warning("Usage telemetry persistence failed: %s", type(exc).__name__)
        return 0
    finally:
        if owns_client:
            client.close()

def fetch_persisted_api_usage_records(*, hours: int, settings: Settings | None = None, http_client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """Read persisted provider attempts for the analytics window; gracefully fall back when unavailable."""
    cfg = settings or get_settings()
    url = cfg.supabase_url.strip().rstrip('/')
    key = cfg.supabase_service_role_key.strip()
    if not url or not key:
        return []
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=8.0)
    try:
        from datetime import timedelta, timezone
        since = (datetime.now(timezone.utc) - timedelta(hours=max(1, hours))).isoformat()
        response = client.get(
            f'{url}/rest/v1/api_usage_records',
            params={'select': '*', 'created_at': f'gte.{since}', 'order': 'created_at.desc', 'limit': '1000'},
            headers={'apikey': key, 'Authorization': f'Bearer {key}'},
        )
        response.raise_for_status()
        rows = response.json()
        result = []
        for row in rows if isinstance(rows, list) else []:
            tokens = {
                'prompt_tokens': row.get('prompt_tokens'),
                'output_tokens': row.get('visible_output_tokens'),
                'reasoning_tokens': row.get('reasoning_tokens'),
                'total_tokens': row.get('api_reported_total_tokens'),
                'tool_use_prompt_tokens': row.get('tool_use_prompt_tokens'),
                'cached_content_tokens': row.get('cached_content_tokens'),
                'embedding_tokens': row.get('embedding_tokens'),
                'token_source': row.get('token_source'),
                'prompt_tokens_details': row.get('input_tokens_by_modality'),
                'candidates_tokens_details': row.get('output_tokens_by_modality'),
            }
            result.append({
                'request_id': row.get('request_id'), 'conversation_id': row.get('conversation_id'),
                'provider': row.get('provider') or 'google', 'model': row.get('model'),
                'api_call_type': row.get('api_call_type'), 'attempt_number': row.get('attempt_number') or 1,
                'request_status': row.get('request_status') or 'success',
                'usage_available': any(v is not None for v in tokens.values()),
                'normalized_tokens': tokens, 'raw_usage_metadata': row.get('raw_usage_metadata'),
                'timestamp': row.get('created_at') or '', 'estimated_cost_usd': row.get('estimated_cost_usd'),
                'paid_tier_estimated_cost_usd': None, 'verified_billing_cost_usd': row.get('verified_billing_cost_usd'),
                'cost_status': row.get('cost_status'), 'pricing_tier': row.get('pricing_tier'),
                'sync_source': row.get('sync_source') or 'gemini_sdk', 'user_id': row.get('user_id') or 'anonymous',
            })
        return result
    except Exception as exc:
        logger.warning('Usage telemetry read failed: %s', type(exc).__name__)
        return []
    finally:
        if owns_client:
            client.close()
