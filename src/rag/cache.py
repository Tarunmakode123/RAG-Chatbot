"""Two-tier exact + Pinecone semantic query cache to cut LLM cost and latency."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import httpx

from src.rag.models import SourceCitation

PINECONE_API_VERSION = "2024-07"


@dataclass
class CacheHit:
    """Cached RAG answer returned without invoking the LLM generator."""

    tier: str  # "exact" or "semantic"
    answer: str
    sources: list[SourceCitation]
    similarity: float = 1.0


def normalize_cache_key(question: str) -> str:
    """Normalize question text for Tier-1 exact cache lookup."""
    lowered = question.strip().lower()
    stripped = re.sub(r"[^\w\s]", "", lowered)
    return re.sub(r"\s+", " ", stripped).strip()


class TwoTierSemanticCache:
    """In-memory exact cache paired with Pinecone Serverless semantic cache."""

    def __init__(
        self,
        *,
        pinecone_api_key: str = "",
        index_host: str = "",
        cache_namespace: str = "brightwave-policies-cache",
        cache_version: str = "v2",
        semantic_threshold: float = 0.95,
        max_exact_entries: int = 256,
        ttl_seconds: int = 86400,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.pinecone_api_key = pinecone_api_key.strip()
        host = index_host.strip().rstrip("/")
        self.index_host = (
            host if (not host or host.startswith("https://")) else f"https://{host}"
        )
        self.cache_namespace = cache_namespace
        self.cache_version = cache_version
        self.semantic_threshold = semantic_threshold
        self.max_exact_entries = max_exact_entries
        self.ttl_seconds = ttl_seconds
        self._http = http_client or httpx.Client(timeout=10.0)
        self._lock = threading.Lock()
        self._exact: OrderedDict[str, tuple[float, str, list[dict[str, Any]]]] = OrderedDict()

    @property
    def semantic_enabled(self) -> bool:
        """Return True when Pinecone credentials are available for Tier-2 semantic caching."""
        return bool(self.pinecone_api_key and self.index_host)

    def _headers(self) -> dict[str, str]:
        return {
            "Api-Key": self.pinecone_api_key,
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": PINECONE_API_VERSION,
        }

    def lookup_exact(self, question: str) -> CacheHit | None:
        """Look up normalized question in Tier-1 in-memory cache."""
        norm = normalize_cache_key(question)
        if not norm:
            return None
        key = f"{self.cache_version}:{norm}"
        now = time.time()
        with self._lock:
            entry = self._exact.get(key)
            if entry is None:
                return None
            expires_at, answer, raw_sources = entry
            if now >= expires_at:
                self._exact.pop(key, None)
                return None
            self._exact.move_to_end(key)
            sources = [SourceCitation.model_validate(s) for s in raw_sources]
            return CacheHit(tier="exact", answer=answer, sources=sources, similarity=1.0)

    def lookup_semantic(self, query_embedding: list[float]) -> CacheHit | None:
        """Query Pinecone cache namespace for semantically equivalent prior questions."""
        if not self.semantic_enabled or not query_embedding:
            return None
        try:
            resp = self._http.post(
                f"{self.index_host}/query",
                headers=self._headers(),
                json={
                    "vector": query_embedding,
                    "topK": 1,
                    "namespace": self.cache_namespace,
                    "includeMetadata": True,
                    "includeValues": False,
                },
            )
            resp.raise_for_status()
            matches = resp.json().get("matches") or []
            if not matches:
                return None
            top = matches[0]
            score = float(top.get("score") or 0.0)
            meta = top.get("metadata") or {}
            if score < self.semantic_threshold:
                return None
            if meta.get("cache_version") != self.cache_version:
                return None
            answer = str(meta.get("answer") or "")
            raw_sources = json.loads(str(meta.get("sources_json") or "[]"))
            if not answer:
                return None
            sources = [SourceCitation.model_validate(s) for s in raw_sources]
            return CacheHit(tier="semantic", answer=answer, sources=sources, similarity=score)
        except Exception:  # noqa: BLE001 - cache miss on transient failure
            return None

    def store(
        self,
        *,
        question: str,
        query_embedding: list[float] | None,
        answer: str,
        sources: list[SourceCitation],
    ) -> None:
        """Save a verified grounded answer into Tier-1 exact cache and Tier-2 Pinecone cache."""
        norm = normalize_cache_key(question)
        if not norm or not answer:
            return

        compact_sources = [s.model_dump() for s in sources[:3]]
        key = f"{self.cache_version}:{norm}"
        with self._lock:
            self._exact[key] = (
                time.time() + self.ttl_seconds,
                answer,
                compact_sources,
            )
            self._exact.move_to_end(key)
            while len(self._exact) > self.max_exact_entries:
                self._exact.popitem(last=False)

        if self.semantic_enabled and query_embedding:
            vec_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
            try:
                self._http.post(
                    f"{self.index_host}/vectors/upsert",
                    headers=self._headers(),
                    json={
                        "namespace": self.cache_namespace,
                        "vectors": [
                            {
                                "id": f"cache::{vec_id}",
                                "values": query_embedding,
                                "metadata": {
                                    "cache_version": self.cache_version,
                                    "normalized_question": norm[:250],
                                    "answer": answer,
                                    "sources_json": json.dumps(compact_sources),
                                },
                            }
                        ],
                    },
                ).raise_for_status()
            except Exception:  # noqa: BLE001 - cache write must never fail requests
                pass
