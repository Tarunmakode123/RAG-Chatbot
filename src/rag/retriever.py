"""Pinecone Serverless REST retriever backed by Gemini query embeddings."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

import httpx

from src.rag.models import RetrievedChunk

if TYPE_CHECKING:
    from google import genai

PINECONE_API_VERSION = "2024-07"


def embed_query(
    query: str,
    api_key: str,
    model: str,
    client: genai.Client | None = None,
) -> list[float]:
    """Embed a search query using google-genai with RETRIEVAL_QUERY task type."""
    if client is None:
        from google import genai as google_genai

        client = google_genai.Client(api_key=api_key)

    from google.genai import types

    response = client.models.embed_content(
        model=model,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    embeddings = response.embeddings or []
    if not embeddings or not embeddings[0].values:
        raise RuntimeError("Gemini embedding API returned an empty query embedding.")
    return list(embeddings[0].values)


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
