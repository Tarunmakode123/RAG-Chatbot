"""Per-user rolling token quota management with Upstash Redis REST and in-memory fallback."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import httpx


def _dedup_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate API usage records by (provider, request_id, api_call_type, attempt_number)."""
    seen: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        provider = str(rec.get("provider") or "google").lower()
        req_id = str(rec.get("request_id") or rec.get("run_id") or "")
        call_type = str(rec.get("api_call_type") or "generator")
        attempt = int(rec.get("attempt_number") or 1)
        key = (provider, req_id, call_type, attempt)
        if key not in seen:
            seen[key] = dict(rec)
        else:
            existing = seen[key]
            if (existing.get("raw_usage_metadata") is None and rec.get("raw_usage_metadata") is not None) or (
                not existing.get("usage_available") and rec.get("usage_available")
            ):
                seen[key] = dict(rec)
    return list(seen.values())


def calculate_quota_usage_breakdown(
    *,
    api_usage_records: list[dict[str, Any]] | None = None,
    token_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute separate generator/embedding and combined RAG quota deltas without fabricating missing usage."""
    usage = token_usage or {}
    deduped = _dedup_records(list(api_usage_records or []))

    emb_tokens: int | None
    emb_missing = False
    gen_tokens = 0
    gen_missing = False
    emb_calls = 0
    gen_calls = 0

    if deduped:
        emb_recs = [r for r in deduped if r.get("api_call_type") == "embedding"]
        gen_recs = [r for r in deduped if r.get("api_call_type") == "generator"]
        emb_calls = len(emb_recs)
        gen_calls = len(gen_recs)

        if emb_calls == 0:
            emb_tokens = 0
        else:
            verified_emb: list[int] = []
            for er in emb_recs:
                tok = er.get("normalized_tokens") or er
                ev = tok.get("embedding_tokens")
                if ev is None:
                    emb_missing = True
                else:
                    verified_emb.append(max(0, int(ev)))
            emb_tokens = None if emb_missing else sum(verified_emb)

        for gr in gen_recs:
            tok = gr.get("normalized_tokens") or gr
            tv = tok.get("total_tokens")
            if tv is None:
                gen_missing = True
            else:
                gen_tokens += max(0, int(tv))
    else:
        emb_calls = int(usage.get("embedding_calls") or 0)
        gen_calls = int(usage.get("llm_calls") or (1 if (usage.get("total_tokens") or 0) > 0 else 0))

        if emb_calls == 0:
            emb_tokens = 0
        elif usage.get("embedding_tokens") is None:
            emb_tokens = None
            emb_missing = True
        else:
            emb_tokens = max(0, int(usage["embedding_tokens"]))

        if gen_calls == 0:
            gen_tokens = 0
        elif usage.get("total_tokens") is None:
            gen_tokens = 0
            gen_missing = True
        else:
            gen_tokens = max(0, int(usage["total_tokens"]))

    if emb_calls == 0 and gen_calls == 0:
        scope = "none"
        combined_rag: int | None = 0
        deduct = 0
    elif gen_calls == 0 and emb_calls > 0:
        if emb_tokens is not None:
            scope = "embedding_only"
            combined_rag = emb_tokens
            deduct = emb_tokens
        else:
            scope = "unavailable"
            combined_rag = None
            deduct = 0
    elif emb_tokens is not None and not gen_missing:
        scope = "combined_rag"
        combined_rag = emb_tokens + gen_tokens
        deduct = combined_rag
    elif emb_missing and not gen_missing:
        # Retrieval ran without verified embedding count: charge verified generator tokens only,
        # never fabricate embedding tokens or treat missing metadata as verified zero.
        scope = "generator_only_embedding_unavailable"
        combined_rag = None
        deduct = gen_tokens
    elif gen_tokens > 0 or (emb_tokens is not None and emb_tokens > 0):
        scope = "partial_usage_unavailable"
        combined_rag = None
        deduct = gen_tokens + (emb_tokens or 0)
    else:
        scope = "unavailable"
        combined_rag = None
        deduct = 0

    return {
        "embedding_calls": emb_calls,
        "generator_calls": gen_calls,
        "embedding_tokens": emb_tokens,
        "generator_tokens": gen_tokens if not (gen_calls > 0 and gen_missing and gen_tokens == 0) else None,
        "combined_rag_tokens": combined_rag,
        "quota_tokens_deducted": deduct,
        "embedding_metadata_available": not emb_missing,
        "generator_metadata_available": not gen_missing,
        "quota_scope": scope,
    }


@dataclass
class QuotaStatus:
    """Current token quota snapshot distinguishing generator vs combined RAG usage."""

    user_hash: str
    limit_tokens: int
    used_tokens: int
    remaining_tokens: int
    reset_in_seconds: int
    allowed: bool
    generator_tokens_used: int = 0
    embedding_tokens_used: int | None = 0
    combined_rag_tokens_used: int | None = 0
    embedding_metadata_complete: bool = True
    quota_scope: str = "combined_rag"
    last_request_tokens: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize quota metrics for API responses and LangSmith metadata."""
        payload: dict[str, Any] = {
            "user_hash": self.user_hash,
            "limit_tokens": self.limit_tokens,
            "used_tokens": self.used_tokens,
            "remaining_tokens": self.remaining_tokens,
            "reset_in_seconds": self.reset_in_seconds,
            "allowed": self.allowed,
            "generator_tokens_used": self.generator_tokens_used,
            "embedding_tokens_used": self.embedding_tokens_used,
            "combined_rag_tokens_used": self.combined_rag_tokens_used,
            "embedding_metadata_complete": self.embedding_metadata_complete,
            "quota_scope": self.quota_scope,
        }
        if self.last_request_tokens is not None:
            payload["last_request_tokens"] = self.last_request_tokens
        return payload

    def to_headers(self) -> dict[str, str]:
        """Return standard X-Quota-* HTTP response headers."""
        headers = {
            "X-Quota-Limit": str(self.limit_tokens),
            "X-Quota-Used": str(self.used_tokens),
            "X-Quota-Remaining": str(self.remaining_tokens),
            "X-Quota-Reset": str(self.reset_in_seconds),
            "X-Quota-Generator-Used": str(self.generator_tokens_used),
            "X-Quota-Scope": self.quota_scope,
        }
        if self.embedding_tokens_used is not None:
            headers["X-Quota-Embedding-Used"] = str(self.embedding_tokens_used)
        return headers


class TokenQuotaManager:
    """Enforces daily per-user token budgets across combined RAG (embedding + generator) consumption."""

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
        # Local store: user_hash -> {used, gen, emb, unverified_emb, expires_at}
        self._local_usage: dict[str, dict[str, Any]] = {}
        # Bounded idempotency set for request_id deduplication
        self._seen_request_ids: set[str] = set()
        self._seen_request_order: deque[str] = deque(maxlen=2048)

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

    def _build_status(
        self,
        *,
        user_hash: str,
        used: int,
        gen_used: int,
        emb_used: int,
        unverified_emb: int,
        ttl: int,
        last_request_tokens: dict[str, Any] | None = None,
        limit_tokens: int | None = None,
    ) -> QuotaStatus:
        effective_limit = max(100, int(limit_tokens or self.daily_limit_tokens))
        remaining = max(0, effective_limit - used)
        emb_complete = unverified_emb == 0
        reported_emb: int | None = None if (not emb_complete and emb_used == 0) else emb_used
        combined_rag: int | None = (
            (emb_used + gen_used) if emb_complete else None
        )
        scope = (
            "combined_rag"
            if emb_complete
            else ("generator_only_embedding_unavailable" if emb_used == 0 else "partial_embedding_unavailable")
        )
        return QuotaStatus(
            user_hash=user_hash,
            limit_tokens=effective_limit,
            used_tokens=used,
            remaining_tokens=remaining,
            reset_in_seconds=max(1, int(ttl)),
            allowed=remaining > 0,
            generator_tokens_used=gen_used,
            embedding_tokens_used=reported_emb,
            combined_rag_tokens_used=combined_rag,
            embedding_metadata_complete=emb_complete,
            quota_scope=scope,
            last_request_tokens=last_request_tokens,
        )

    def check_available(self, raw_user_id: str, *, limit_tokens: int | None = None) -> QuotaStatus:
        """Check whether the user still has remaining daily token budget."""
        user_hash = self.hash_user_id(raw_user_id)

        if self.uses_redis:
            try:
                key = f"brightwave:quota:{user_hash}"
                gen_key = f"{key}:gen"
                emb_key = f"{key}:emb"
                miss_key = f"{key}:emb_missing"
                results = self._redis_pipeline(
                    [["GET", key], ["TTL", key], ["GET", gen_key], ["GET", emb_key], ["GET", miss_key]]
                )
                used = int(results[0] or 0)
                ttl_raw = results[1]
                ttl = int(ttl_raw) if ttl_raw is not None and int(ttl_raw) > 0 else self.window_seconds
                gen_used = int(results[2]) if len(results) > 2 and results[2] is not None else used
                emb_used = int(results[3]) if len(results) > 3 and results[3] is not None else 0
                unverified_emb = int(results[4]) if len(results) > 4 and results[4] is not None else 0
                return self._build_status(
                    user_hash=user_hash,
                    used=used,
                    gen_used=gen_used,
                    emb_used=emb_used,
                    unverified_emb=unverified_emb,
                    ttl=ttl,
                    limit_tokens=limit_tokens,
                )
            except Exception:  # noqa: BLE001 - fall back to in-memory if Redis blips
                pass

        now = time.time()
        with self._lock:
            entry = self._local_usage.get(user_hash)
            if not entry or now >= entry["expires_at"]:
                entry = {
                    "used": 0,
                    "gen": 0,
                    "emb": 0,
                    "unverified_emb": 0,
                    "expires_at": now + self.window_seconds,
                }
                self._local_usage[user_hash] = entry
            return self._build_status(
                user_hash=user_hash,
                used=int(entry["used"]),
                gen_used=int(entry["gen"]),
                emb_used=int(entry["emb"]),
                unverified_emb=int(entry["unverified_emb"]),
                ttl=max(1, int(entry["expires_at"] - now)),
                limit_tokens=limit_tokens,
            )

    def reset_user_hash(self, user_hash: str) -> bool:
        """Reset quota counters for an already-hashed user identifier."""
        if len(user_hash) != 16 or any(ch not in "0123456789abcdef" for ch in user_hash.lower()):
            raise ValueError("Invalid user hash.")
        with self._lock:
            self._local_usage.pop(user_hash, None)
            self._seen_request_ids.clear()
            self._seen_request_order.clear()
        if self.uses_redis:
            key = f"brightwave:quota:{user_hash}"
            self._redis_pipeline([["DEL", key, f"{key}:gen", f"{key}:emb", f"{key}:emb_missing"]])
        return True
    def _mark_seen_request(self, request_id: str | None) -> bool:
        """Return True if request_id is new (or None); False if already consumed."""
        if not request_id:
            return True
        if request_id in self._seen_request_ids:
            return False
        if len(self._seen_request_order) == self._seen_request_order.maxlen:
            evicted = self._seen_request_order.popleft()
            self._seen_request_ids.discard(evicted)
        self._seen_request_ids.add(request_id)
        self._seen_request_order.append(request_id)
        return True

    def consume_usage(
        self,
        raw_user_id: str,
        *,
        api_usage_records: list[dict[str, Any]] | None = None,
        token_usage: dict[str, Any] | None = None,
        request_id: str | None = None,
        limit_tokens: int | None = None,
    ) -> QuotaStatus:
        """Consume verified embedding + generator tokens idempotently and update separate counters."""
        breakdown = calculate_quota_usage_breakdown(
            api_usage_records=api_usage_records,
            token_usage=token_usage,
        )
        return self.consume(
            raw_user_id,
            breakdown["quota_tokens_deducted"],
            generator_tokens=breakdown["generator_tokens"] or 0,
            embedding_tokens=breakdown["embedding_tokens"],
            request_id=request_id,
            last_request_tokens=breakdown,
            limit_tokens=limit_tokens,
        )

    def consume(
        self,
        raw_user_id: str,
        tokens: int,
        *,
        generator_tokens: int | None = None,
        embedding_tokens: int | None = 0,
        request_id: str | None = None,
        last_request_tokens: dict[str, Any] | None = None,
        limit_tokens: int | None = None,
    ) -> QuotaStatus:
        """Deduct verified tokens after Gemini calls and return updated quota status."""
        user_hash = self.hash_user_id(raw_user_id)
        delta = max(0, int(tokens))
        gen_delta = max(0, int(generator_tokens)) if generator_tokens is not None else delta
        emb_missing_delta = 1 if embedding_tokens is None else 0
        emb_delta = 0 if embedding_tokens is None else max(0, int(embedding_tokens))

        with self._lock:
            is_new = self._mark_seen_request(request_id)
        if not is_new:
            status = self.check_available(raw_user_id, limit_tokens=limit_tokens)
            if last_request_tokens is not None:
                status.last_request_tokens = last_request_tokens
            return status

        if self.uses_redis:
            try:
                key = f"brightwave:quota:{user_hash}"
                gen_key = f"{key}:gen"
                emb_key = f"{key}:emb"
                miss_key = f"{key}:emb_missing"
                if delta > 0 or emb_missing_delta > 0:
                    cmds: list[list[object]] = [
                        ["INCRBY", key, delta],
                        ["TTL", key],
                        ["INCRBY", gen_key, gen_delta],
                        ["INCRBY", emb_key, emb_delta],
                        ["INCRBY", miss_key, emb_missing_delta],
                    ]
                    results = self._redis_pipeline(cmds)
                    used = int(results[0] or 0)
                    ttl_raw = results[1]
                    if ttl_raw is None or int(ttl_raw) < 0:
                        self._redis_pipeline(
                            [
                                ["EXPIRE", key, self.window_seconds],
                                ["EXPIRE", gen_key, self.window_seconds],
                                ["EXPIRE", emb_key, self.window_seconds],
                                ["EXPIRE", miss_key, self.window_seconds],
                            ]
                        )
                        ttl = self.window_seconds
                    else:
                        ttl = int(ttl_raw)
                    gen_used = int(results[2]) if len(results) > 2 and results[2] is not None else gen_delta
                    emb_used = int(results[3]) if len(results) > 3 and results[3] is not None else emb_delta
                    unverified_emb = (
                        int(results[4]) if len(results) > 4 and results[4] is not None else emb_missing_delta
                    )
                    return self._build_status(
                        user_hash=user_hash,
                        used=used,
                        gen_used=gen_used,
                        emb_used=emb_used,
                        unverified_emb=unverified_emb,
                        ttl=ttl,
                        last_request_tokens=last_request_tokens,
                        limit_tokens=limit_tokens,
                    )
                status = self.check_available(raw_user_id)
                status.last_request_tokens = last_request_tokens
                return status
            except Exception:  # noqa: BLE001
                pass

        now = time.time()
        with self._lock:
            entry = self._local_usage.get(user_hash)
            if not entry or now >= entry["expires_at"]:
                entry = {
                    "used": 0,
                    "gen": 0,
                    "emb": 0,
                    "unverified_emb": 0,
                    "expires_at": now + self.window_seconds,
                }
            entry["used"] = int(entry["used"]) + delta
            entry["gen"] = int(entry["gen"]) + gen_delta
            entry["emb"] = int(entry["emb"]) + emb_delta
            entry["unverified_emb"] = int(entry["unverified_emb"]) + emb_missing_delta
            self._local_usage[user_hash] = entry
            return self._build_status(
                user_hash=user_hash,
                used=int(entry["used"]),
                gen_used=int(entry["gen"]),
                emb_used=int(entry["emb"]),
                unverified_emb=int(entry["unverified_emb"]),
                ttl=max(1, int(entry["expires_at"] - now)),
                last_request_tokens=last_request_tokens,
                limit_tokens=limit_tokens,
            )
