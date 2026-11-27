"""Unit tests for the NumPy cosine-similarity VectorRetriever."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.rag.models import IndexedChunk, IndexMetadata, VectorIndex
from src.rag.retriever import VectorRetriever


def _make_index() -> VectorIndex:
    chunks = [
        IndexedChunk(
            chunk_id="Brightwave_HR_Policy_Handbook.pdf::p2::c0",
            source_file="Brightwave_HR_Policy_Handbook.pdf",
            page=2,
            chunk_index=0,
            text="Employees receive 20 days of annual earned leave per calendar year.",
            embedding=[1.0, 0.0, 0.0],
        ),
        IndexedChunk(
            chunk_id="Brightwave_IT_Security_Policy.pdf::p4::c0",
            source_file="Brightwave_IT_Security_Policy.pdf",
            page=4,
            chunk_index=0,
            text="VPN and MFA are mandatory for all remote corporate access.",
            embedding=[0.0, 1.0, 0.0],
        ),
        IndexedChunk(
            chunk_id="Brightwave_HR_Policy_Handbook.pdf::p5::c0",
            source_file="Brightwave_HR_Policy_Handbook.pdf",
            page=5,
            chunk_index=0,
            text="Hybrid work allows up to 2 remote days per week with manager approval.",
            embedding=[0.7, 0.7, 0.0],
        ),
    ]
    return VectorIndex(
        metadata=IndexMetadata(
            embed_model="test-embed",
            chunk_size=800,
            chunk_overlap=150,
            total_chunks=len(chunks),
            source_files=[
                "Brightwave_HR_Policy_Handbook.pdf",
                "Brightwave_IT_Security_Policy.pdf",
            ],
            created_at="2026-01-01T00:00:00Z",
        ),
        chunks=chunks,
    )


def test_search_by_vector_ranks_by_cosine_similarity() -> None:
    retriever = VectorRetriever(_make_index())
    results = retriever.search_by_vector([2.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "Brightwave_HR_Policy_Handbook.pdf::p2::c0"
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].chunk_id == "Brightwave_HR_Policy_Handbook.pdf::p5::c0"
    assert results[1].score == pytest.approx(0.7071, abs=1e-3)


def test_retrieve_embeds_query_and_returns_top_k() -> None:
    retriever = VectorRetriever(_make_index())

    class FakeModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            assert model == "test-embed"
            assert "VPN" in contents
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 3.0, 0.0])])

    fake_client = SimpleNamespace(models=FakeModels())
    results = retriever.retrieve(
        "Is VPN required?",
        api_key="key",
        embed_model="test-embed",
        top_k=1,
        client=fake_client,  # type: ignore[arg-type]
    )

    assert len(results) == 1
    assert results[0].source_file == "Brightwave_IT_Security_Policy.pdf"
    assert results[0].page == 4
    assert results[0].score == pytest.approx(1.0, abs=1e-5)


def test_empty_index_returns_no_results() -> None:
    empty_index = VectorIndex(
        metadata=IndexMetadata(
            embed_model="test-embed",
            chunk_size=800,
            chunk_overlap=150,
            total_chunks=0,
            source_files=[],
            created_at="",
        ),
        chunks=[],
    )
    retriever = VectorRetriever(empty_index)
    assert retriever.search_by_vector([1.0, 0.0], top_k=4) == []


def test_dimension_mismatch_raises_value_error() -> None:
    retriever = VectorRetriever(_make_index())
    with pytest.raises(ValueError, match="dimension"):
        retriever.search_by_vector([1.0, 0.0], top_k=2)


def test_from_file_roundtrip(tmp_path: Path) -> None:
    index_path = tmp_path / "index.json"
    index_path.write_text(_make_index().model_dump_json(), encoding="utf-8")
    loaded = VectorRetriever.from_file(index_path)
    assert len(loaded.chunks) == 3
