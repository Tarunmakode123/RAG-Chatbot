"""In-memory NumPy cosine-similarity retriever backed by precomputed data/index.json."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.rag.models import IndexedChunk, RetrievedChunk, VectorIndex

if TYPE_CHECKING:
    from google import genai


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize rows of a 2D float32 array to unit length safely."""
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe_norms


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


class VectorRetriever:
    """Stateless cosine-similarity retriever loaded once from a VectorIndex JSON file."""

    def __init__(self, index: VectorIndex) -> None:
        """Precompute normalized float32 embedding matrix for fast dot-product search."""
        self.index = index
        self.chunks: list[IndexedChunk] = index.chunks
        if self.chunks:
            raw = np.asarray([chunk.embedding for chunk in self.chunks], dtype=np.float32)
            self._matrix = _l2_normalize_rows(raw)
        else:
            self._matrix = np.empty((0, 0), dtype=np.float32)

    @classmethod
    def from_file(cls, index_path: Path) -> VectorRetriever:
        """Load and validate VectorIndex from disk."""
        if not index_path.exists():
            raise FileNotFoundError(
                f"Vector index not found at {index_path}. Run `python scripts/ingest.py` first."
            )
        index = VectorIndex.model_validate_json(index_path.read_text(encoding="utf-8"))
        return cls(index)

    def search_by_vector(self, query_embedding: list[float], top_k: int = 4) -> list[RetrievedChunk]:
        """Return top-k chunks ranked by cosine similarity against query_embedding."""
        if not self.chunks or top_k <= 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        if self._matrix.shape[1] != q_vec.shape[0]:
            raise ValueError(
                f"Query embedding dimension {q_vec.shape[0]} does not match "
                f"index dimension {self._matrix.shape[1]}."
            )

        q_unit = q_vec / q_norm
        scores = self._matrix @ q_unit
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    page=chunk.page,
                    text=chunk.text,
                    score=float(scores[int(idx)]),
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
        client: genai.Client | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query string and return the top-k matching chunks."""
        if not query.strip() or not self.chunks:
            return []
        vector = embed_query(query, api_key=api_key, model=embed_model, client=client)
        return self.search_by_vector(vector, top_k=top_k)


@lru_cache(maxsize=4)
def load_cached_retriever(index_path_str: str) -> VectorRetriever:
    """Load and cache VectorRetriever across warm serverless invocations."""
    return VectorRetriever.from_file(Path(index_path_str))
