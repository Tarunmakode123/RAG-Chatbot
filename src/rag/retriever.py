"""Pinecone Serverless REST retriever backed by Gemini query embeddings."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import httpx

from src.rag.models import RetrievedChunk

if TYPE_CHECKING:
    from google import genai

PINECONE_API_VERSION = "2024-07"


def _extract_embed_tokens(
    response: object, count_result: object | None, query: str
) -> tuple[int | None, str, dict[str, Any] | None]:
    """Read Gemini embedding tokens from usageMetadata or count_tokens; return None if unavailable."""
    usage = getattr(response, "usage_metadata", None)
    raw_meta: dict[str, Any] | None = None
    if usage is not None:
        raw_meta = {}
        for k in ("prompt_token_count", "total_token_count", "billable_character_count"):
            v = getattr(usage, k, None)
            if v is not None:
                raw_meta[k] = int(v)
        tok = getattr(usage, "prompt_token_count", None)
        if tok is None:
            tok = getattr(usage, "total_token_count", None)
        if tok is not None:
            return int(tok), "api_usage_metadata", raw_meta

    if count_result is not None:
        tok = getattr(count_result, "total_tokens", None)
        if tok is not None:
            return int(tok), "gemini_count_tokens", raw_meta

    return None, "unavailable", raw_meta


def embed_query_with_usage(
    query: str,
    api_key: str,
    model: str,
    client: genai.Client | None = None,
) -> tuple[list[float], dict[str, Any]]:
    """Embed a query and return both its vector and Gemini embedding token/call usage."""
    if client is None:
        from google import genai as google_genai

        client = google_genai.Client(api_key=api_key)

    from google.genai import types

    models_api = client.models
    can_count = callable(getattr(models_api, "count_tokens", None))

    def _run_embed() -> Any:
        return models_api.embed_content(
            model=model,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )

    def _run_count() -> Any:
        try:
            return models_api.count_tokens(model=model, contents=query)
        except Exception:  # noqa: BLE001 - non-critical telemetry count fallback
            return None

    if can_count and query.strip():
        # Token counting is optional telemetry, never a prerequisite for answering.
        # Do not use the executor context manager here: its shutdown waits for a
        # stuck count_tokens request and can hold the whole Vercel invocation open.
        pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gemini-usage")
        embed_future = pool.submit(_run_embed)
        count_future = pool.submit(_run_count)
        try:
            response = embed_future.result()
            try:
                count_result = count_future.result(timeout=2.0)
            except FutureTimeoutError:
                count_result = None
        finally:
            # The embedding result is required; count_tokens is best-effort only.
            # Cancel it if it has not started and never wait for a slow telemetry call.
            if not embed_future.done():
                embed_future.cancel()
            if not count_future.done():
                count_future.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        response = _run_embed()
        count_result = None

    embeddings = response.embeddings or []
    if not embeddings or not embeddings[0].values:
        raise RuntimeError("Gemini embedding API returned an empty query embedding.")
    embed_tokens, token_source, raw_meta = _extract_embed_tokens(response, count_result, query)
    return list(embeddings[0].values), {
        "embedding_calls": 1,
        "embedding_tokens": embed_tokens,
        "token_source": token_source,
        "embedding_raw_usage_metadata": raw_meta,
        "embedding_chars": len(query),
    }


def embed_query(
    query: str,
    api_key: str,
    model: str,
    client: genai.Client | None = None,
) -> list[float]:
    """Embed a search query using google-genai with RETRIEVAL_QUERY task type."""
    vector, _ = embed_query_with_usage(query, api_key=api_key, model=model, client=client)
    return vector


def prune_and_balance_contexts(
    chunks: list[RetrievedChunk],
    *,
    max_chunks: int = 3,
    score_gap: float = 0.08,
    min_threshold: float = 0.62,
    max_chars: int = 1600,
) -> list[RetrievedChunk]:
    """Prune low-value trailing chunks while preserving multi-document coverage."""
    if not chunks:
        return []

    best_score = chunks[0].score
    if best_score < min_threshold:
        return []

    score_floor = max(min_threshold, best_score - score_gap)
    candidates = [c for c in chunks if c.score >= score_floor]
    if not candidates:
        candidates = [chunks[0]]

    # Multi-doc balancing: if a second PDF also cleared the relevance floor, ensure 1 slot for it.
    selected: list[RetrievedChunk] = [candidates[0]]
    seen_ids = {candidates[0].chunk_id}
    distinct_files = {c.source_file for c in candidates}

    if len(distinct_files) > 1 and max_chunks >= 2:
        for cand in candidates[1:]:
            if cand.source_file != candidates[0].source_file and cand.chunk_id not in seen_ids:
                selected.append(cand)
                seen_ids.add(cand.chunk_id)
                break

    for cand in candidates[1:]:
        if len(selected) >= max_chunks:
            break
        if cand.chunk_id not in seen_ids:
            selected.append(cand)
            seen_ids.add(cand.chunk_id)

    # Enforce character budget while always keeping at least the top chunk.
    budgeted: list[RetrievedChunk] = []
    running_chars = 0
    for idx, chunk in enumerate(selected):
        if idx == 0 or running_chars + len(chunk.text) <= max_chars:
            budgeted.append(chunk)
            running_chars += len(chunk.text)

    return budgeted


class PineconeRetriever:
    """Stateless Pinecone REST retriever for serverless policy Q&A."""

    def __init__(
        self,
        *,
        pinecone_api_key: str,
        index_host: str,
        namespace: str = "brightwave-policies",
        http_client: httpx.Client | None = None,
    ) -> None:
        self.pinecone_api_key = pinecone_api_key
        host = index_host.strip().rstrip("/")
        self.index_host = host if host.startswith("https://") else f"https://{host}"
        self.namespace = namespace
        self._http = http_client or httpx.Client(timeout=15.0)

    def _headers(self) -> dict[str, str]:
        return {
            "Api-Key": self.pinecone_api_key,
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": PINECONE_API_VERSION,
        }

    def describe_stats(self, namespace: str | None = None) -> int:
        """Return number of vectors stored in the target Pinecone namespace (or total)."""
        target_ns = self.namespace if namespace is None else namespace
        resp = self._http.post(
            f"{self.index_host}/describe_index_stats",
            headers=self._headers(),
            json={},
        )
        resp.raise_for_status()
        data = resp.json()
        namespaces: dict[str, Any] = data.get("namespaces") or {}
        if target_ns:
            ns_info = namespaces.get(target_ns) or {}
            return int(ns_info.get("vectorCount", 0) or 0)
        return int(data.get("totalVectorCount", 0) or 0)

    def query_by_vector(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 4,
        namespace: str | None = None,
    ) -> list[RetrievedChunk]:
        """Query Pinecone /query endpoint and map matches into RetrievedChunk objects."""
        if not query_embedding or top_k <= 0:
            return []

        target_ns = self.namespace if namespace is None else namespace
        payload: dict[str, Any] = {
            "vector": query_embedding,
            "topK": top_k,
            "includeMetadata": True,
            "includeValues": False,
        }
        if target_ns:
            payload["namespace"] = target_ns

        resp = self._http.post(
            f"{self.index_host}/query",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        matches = resp.json().get("matches") or []

        results: list[RetrievedChunk] = []
        for match in matches:
            meta = match.get("metadata") or {}
            source_file = str(meta.get("source_file") or "")
            page = int(meta.get("page") or 1)
            text = str(meta.get("text") or "")
            if not source_file or not text:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=str(match.get("id") or meta.get("chunk_id") or ""),
                    source_file=source_file,
                    page=page,
                    text=text,
                    score=float(match.get("score") or 0.0),
                )
            )
        return results

    def retrieve(
        self,
        query: str,
        *,
        api_key: str,
        embed_model: str,
        top_k: int = 4,
        namespace: str | None = None,
        client: genai.Client | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query string with Gemini and query Pinecone for top-k matching chunks."""
        if not query.strip():
            return []
        vector = embed_query(query, api_key=api_key, model=embed_model, client=client)
        return self.query_by_vector(vector, top_k=top_k, namespace=namespace)


@lru_cache(maxsize=4)
def load_cached_retriever(
    pinecone_api_key: str,
    index_host: str,
    namespace: str = "brightwave-policies",
) -> PineconeRetriever:
    """Cache PineconeRetriever instance across warm serverless invocations."""
    return PineconeRetriever(
        pinecone_api_key=pinecone_api_key,
        index_host=index_host,
        namespace=namespace,
    )
