"""Per-user rolling token quota management with Upstash Redis REST and in-memory fallback."""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass

import httpx


@dataclass
class QuotaStatus:
    """Current token quota snapshot for a single user/client."""

    user_hash: str
    limit_tokens: int
    used_tokens: int
    remaining_tokens: int
    reset_in_seconds: int
    allowed: bool

    def to_dict(self) -> dict[str, int | str | bool]:
        """Serialize quota metrics for API responses and LangSmith metadata."""
        return {
            "user_hash": self.user_hash,
            "limit_tokens": self.limit_tokens,
            "used_tokens": self.used_tokens,
            "remaining_tokens": self.remaining_tokens,
            "reset_in_seconds": self.reset_in_seconds,
            "allowed": self.allowed,
        }

    def to_headers(self) -> dict[str, str]:
        """Return standard X-Quota-* HTTP response headers."""
        return {
            "X-Quota-Limit": str(self.limit_tokens),
            "X-Quota-Used": str(self.used_tokens),
            "X-Quota-Remaining": str(self.remaining_tokens),
            "X-Quota-Reset": str(self.reset_in_seconds),
        }


class TokenQuotaManager:
    """Enforces daily per-user token budgets to govern Gemini API costs."""

    def __init__(
        self,
        *,
        daily_limit_tokens: int = 15000,
        window_seconds: int = 86400,
        upstash_url: str = "",
        upstash_token: str = "",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.daily_limit_tokens = daily_limit_tokens
        self.window_seconds = window_seconds
        self.upstash_url = upstash_url.strip().rstrip("/")
        self.upstash_token = upstash_token.strip()
        self._http = http_client or httpx.Client(timeout=5.0)
        self._lock = threading.Lock()
        # Local fallback store: user_hash -> (used_tokens, window_expires_at_epoch)
        self._local_usage: dict[str, tuple[int, float]] = {}

    @property
    def uses_redis(self) -> bool:
        """Return True when Upstash Redis REST credentials are configured."""
        return bool(self.upstash_url and self.upstash_token)

    @staticmethod
    def hash_user_id(raw_identifier: str) -> str:
        """Hash client identifier/IP so raw IPs/IDs are never stored in telemetry."""
        clean = (raw_identifier or "anonymous").strip()
        return hashlib.sha256(clean.encode("utf-8")).hexdigest()[:16]

    def _redis_pipeline(self, commands: list[list[object]]) -> list[object]:
        resp = self._http.post(
            f"{self.upstash_url}/pipeline",
            headers={
                "Authorization": f"Bearer {self.upstash_token}",
                "Content-Type": "application/json",
            },
            json=commands,
        )
        resp.raise_for_status()
        return [item.get("result") for item in resp.json()]

    def check_available(self, raw_user_id: str) -> QuotaStatus:
        """Check whether the user still has remaining daily token budget."""
        user_hash = self.hash_user_id(raw_user_id)

        if self.uses_redis:
            try:
                key = f"brightwave:quota:{user_hash}"
                used_raw, ttl_raw = self._redis_pipeline([["GET", key], ["TTL", key]])
                used = int(used_raw or 0)
                ttl = int(ttl_raw) if ttl_raw is not None and int(ttl_raw) > 0 else self.window_seconds
                remaining = max(0, self.daily_limit_tokens - used)
                return QuotaStatus(
                    user_hash=user_hash,
                    limit_tokens=self.daily_limit_tokens,
                    used_tokens=used,
                    remaining_tokens=remaining,
                    reset_in_seconds=ttl,
                    allowed=remaining > 0,
                )
            except Exception:  # noqa: BLE001 - fall back to in-memory if Redis blips
                pass

        now = time.time()
        with self._lock:
            used, expires_at = self._local_usage.get(user_hash, (0, now + self.window_seconds))
            if now >= expires_at:
                used = 0
                expires_at = now + self.window_seconds
                self._local_usage[user_hash] = (0, expires_at)
            remaining = max(0, self.daily_limit_tokens - used)
            return QuotaStatus(
                user_hash=user_hash,
                limit_tokens=self.daily_limit_tokens,
                used_tokens=used,
                remaining_tokens=remaining,
                reset_in_seconds=max(1, int(expires_at - now)),
                allowed=remaining > 0,
            )

    def consume(self, raw_user_id: str, tokens: int) -> QuotaStatus:
        """Deduct actual tokens used after a Gemini call and return updated quota status."""
        user_hash = self.hash_user_id(raw_user_id)
        delta = max(0, int(tokens))

        if self.uses_redis:
            try:
                key = f"brightwave:quota:{user_hash}"
                if delta > 0:
                    new_used, ttl_raw = self._redis_pipeline(
                        [
                            ["INCRBY", key, delta],
                            ["TTL", key],
                        ]
                    )
                    if ttl_raw is None or int(ttl_raw) < 0:
                        self._redis_pipeline([["EXPIRE", key, self.window_seconds]])
                        ttl = self.window_seconds
                    else:
                        ttl = int(ttl_raw)
                    used = int(new_used or 0)
                else:
                    return self.check_available(raw_user_id)
                remaining = max(0, self.daily_limit_tokens - used)
                return QuotaStatus(
                    user_hash=user_hash,
                    limit_tokens=self.daily_limit_tokens,
                    used_tokens=used,
                    remaining_tokens=remaining,
                    reset_in_seconds=ttl,
                    allowed=remaining > 0,
                )
            except Exception:  # noqa: BLE001
                pass

        now = time.time()
        with self._lock:
            used, expires_at = self._local_usage.get(user_hash, (0, now + self.window_seconds))
            if now >= expires_at:
                used = 0
                expires_at = now + self.window_seconds
            used += delta
            self._local_usage[user_hash] = (used, expires_at)
            remaining = max(0, self.daily_limit_tokens - used)
            return QuotaStatus(
                user_hash=user_hash,
                limit_tokens=self.daily_limit_tokens,
                used_tokens=used,
                remaining_tokens=remaining,
                reset_in_seconds=max(1, int(expires_at - now)),
                allowed=remaining > 0,
            )
