"""Unit tests for the Pinecone Serverless REST retriever."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from src.rag.models import RetrievedChunk
from src.rag.retriever import PineconeRetriever, hybrid_rerank


def _mock_pinecone_retriever() -> tuple[PineconeRetriever, list[dict[str, object]]]:
    calls: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append({"path": request.url.path, "headers": dict(request.headers), "body": body})
        if request.url.path == "/describe_index_stats":
            return httpx.Response(
                200,
                json={
                    "namespaces": {"brightwave-policies": {"vectorCount": 42}},
                    "totalVectorCount": 42,
                },
            )
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "id": "Brightwave_IT_Security_Policy.pdf::p4::c0",
                            "score": 0.91,
                            "metadata": {
                                "source_file": "Brightwave_IT_Security_Policy.pdf",
                                "page": 4,
                                "text": "VPN and MFA are mandatory for all remote corporate access.",
                            },
                        },
                        {
                            "id": "Brightwave_HR_Policy_Handbook.pdf::p2::c0",
                            "score": 0.62,
                            "metadata": {
                                "source_file": "Brightwave_HR_Policy_Handbook.pdf",
                                "page": 2,
                                "text": "Employees receive 20 days of annual leave.",
                            },
                        },
                    ]
                },
            )
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    retriever = PineconeRetriever(
        pinecone_api_key="pc-test-key",
        index_host="https://example-index.svc.pinecone.io",
        namespace="brightwave-policies",
        http_client=client,
    )
    return retriever, calls


def test_query_by_vector_maps_pinecone_matches() -> None:
    retriever, calls = _mock_pinecone_retriever()
    results = retriever.query_by_vector([0.1, 0.9, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].source_file == "Brightwave_IT_Security_Policy.pdf"
    assert results[0].page == 4
    assert results[0].score == 0.91
    assert calls[0]["path"] == "/query"
    assert calls[0]["headers"]["api-key"] == "pc-test-key"  # type: ignore[index]
    assert calls[0]["body"]["namespace"] == "brightwave-policies"  # type: ignore[index]


def test_retrieve_embeds_query_and_queries_pinecone() -> None:
    retriever, _ = _mock_pinecone_retriever()

    class FakeModels:
        def embed_content(self, *, model: str, contents: str, config: object) -> object:
            assert model == "test-embed"
            assert "VPN" in contents
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 1.0, 0.0])])

    results = retriever.retrieve(
        "Is VPN required?",
        api_key="google-key",
        embed_model="test-embed",
        top_k=2,
        client=SimpleNamespace(models=FakeModels()),  # type: ignore[arg-type]
    )

    assert len(results) == 2
    assert results[0].chunk_id == "Brightwave_IT_Security_Policy.pdf::p4::c0"


def test_describe_stats_returns_namespace_vector_count() -> None:
    retriever, _ = _mock_pinecone_retriever()
    assert retriever.describe_stats() == 42


def test_empty_query_returns_no_results() -> None:
    retriever, calls = _mock_pinecone_retriever()
    assert retriever.query_by_vector([], top_k=4) == []
    assert calls == []



def test_hybrid_rerank_uses_lexical_match_and_preserves_dense_scores() -> None:
    dense_first = RetrievedChunk(
        chunk_id="dense",
        source_file="policy.pdf",
        page=1,
        text="General remote work guidance and office expectations.",
        score=0.91,
    )
    lexical_match = RetrievedChunk(
        chunk_id="lexical",
        source_file="policy.pdf",
        page=2,
        text="VPN access requires multi-factor authentication for remote employees.",
        score=0.84,
    )

    ranked = hybrid_rerank(
        "Is VPN access protected by multi-factor authentication?",
        [dense_first, lexical_match],
    )

    assert ranked[0].chunk_id == "lexical"
    assert ranked[0].score == 0.84
    assert ranked[1].score == 0.91


def test_hybrid_rerank_returns_original_candidates_for_blank_query() -> None:
    first = RetrievedChunk(
        chunk_id="a", source_file="policy.pdf", page=1, text="Policy A", score=0.9
    )
    second = RetrievedChunk(
        chunk_id="b", source_file="policy.pdf", page=2, text="Policy B", score=0.8
    )

    assert hybrid_rerank("", [first, second]) == [first, second]
