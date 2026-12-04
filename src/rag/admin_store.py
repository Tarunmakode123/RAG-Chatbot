"""Supabase-backed admin controls for anonymized user hashes."""
from __future__ import annotations

from typing import Any

import httpx

from src.rag.config import Settings


def _request(settings: Settings, method: str, table: str, **kwargs: Any) -> list[dict[str, Any]]:
    url = settings.supabase_url.strip().rstrip("/")
    key = settings.supabase_service_role_key.strip()
    if not url or not key:
        raise RuntimeError("Supabase admin storage is not configured.")
    headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    extra_headers = kwargs.pop("headers", {})
    headers.update(extra_headers)
    with httpx.Client(timeout=8.0) as client:
        response = client.request(method, f"{url}/rest/v1/{table}", headers=headers, **kwargs)
        response.raise_for_status()
        try:
            data = response.json()
            return data if isinstance(data, list) else []
        except ValueError:
            return []


def get_user_controls(settings: Settings, user_hash: str) -> dict[str, Any]:
    rows = _request(settings, "GET", "admin_user_controls", params={"select": "*", "user_hash": f"eq.{user_hash}", "limit": "1"})
    return rows[0] if rows else {}


def list_user_controls(settings: Settings) -> list[dict[str, Any]]:
    return _request(settings, "GET", "admin_user_controls", params={"select": "*", "order": "updated_at.desc", "limit": "500"})


def save_user_control(settings: Settings, *, user_hash: str, is_blocked: bool, daily_token_quota: int | None, note: str, admin_email: str) -> None:
    row = {"user_hash": user_hash, "is_blocked": is_blocked, "daily_token_quota": daily_token_quota, "note": note[:500], "updated_by": admin_email}
    _request(settings, "POST", "admin_user_controls", params={"on_conflict": "user_hash"}, headers={"Prefer": "resolution=merge-duplicates,return=minimal"}, json=row)


def append_audit(settings: Settings, *, admin_email: str, action: str, target_hash: str | None, details: dict[str, Any] | None = None) -> None:
    _request(settings, "POST", "admin_audit_logs", headers={"Prefer": "return=minimal"}, json={"admin_email": admin_email, "action": action, "target_hash": target_hash, "details": details or {}})


def list_audit(settings: Settings, limit: int = 100) -> list[dict[str, Any]]:
    return _request(settings, "GET", "admin_audit_logs", params={"select": "id,admin_email,action,target_hash,details,created_at", "order": "created_at.desc", "limit": str(max(1, min(limit, 500)))})
