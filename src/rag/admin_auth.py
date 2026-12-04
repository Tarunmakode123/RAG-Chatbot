"""Server-side single-super-admin authentication using signed HTTP-only sessions."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any

from src.rag.config import Settings, get_settings

COOKIE_NAME = "brightwave_admin_session"
SESSION_SECONDS = 8 * 60 * 60


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _secret(cfg: Settings) -> bytes:
    secret = cfg.admin_session_secret.strip()
    if len(secret) < 32:
        raise ValueError("ADMIN_SESSION_SECRET must contain at least 32 characters.")
    return secret.encode("utf-8")


def authenticate_admin(email: str, password: str, settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    expected_email = cfg.admin_email.strip().lower()
    expected_password = cfg.admin_password
    if not expected_email or not expected_password or not cfg.admin_session_secret:
        return False
    return secrets.compare_digest(email.strip().lower(), expected_email) and secrets.compare_digest(
        password, expected_password
    )


def create_admin_session(email: str, settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    now = int(time.time())
    payload = _b64(json.dumps({"sub": email.strip().lower(), "iat": now, "exp": now + SESSION_SECONDS}, separators=(",", ":")).encode())
    signature = _b64(hmac.new(_secret(cfg), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{signature}"


def verify_admin_session(token: str | None, settings: Settings | None = None) -> dict[str, Any] | None:
    cfg = settings or get_settings()
    if not token:
        return None
    try:
        payload_part, signature_part = token.split(".", 1)
        expected = _b64(hmac.new(_secret(cfg), payload_part.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature_part, expected):
            return None
        payload = json.loads(_unb64(payload_part))
        if int(payload.get("exp", 0)) <= int(time.time()):
            return None
        if str(payload.get("sub", "")).lower() != cfg.admin_email.strip().lower():
            return None
        return payload
    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None
