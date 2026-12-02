"""Unit tests for per-user token quotas, two-tier caching, context pruning, and model routing."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from api.index import create_app
from src.rag.cache import TwoTierSemanticCache, normalize_cache_key
from src.rag.config import Settings
from src.rag.graph import run_pipeline
from src.rag.models import ChatRequest, RetrievedChunk, SourceCitation
from src.rag.quota import TokenQuotaManager
from src.rag.retriever import PineconeRetriever, prune_and_balance_contexts


def test_token_quota_manager_in_memory_and_upstash_mock() -> None:
    mgr = TokenQuotaManager(daily_limit_tokens=1000, window_seconds=3600)
    s0 = mgr.check_available("user-abc")
    assert s0.allowed is True
    assert s0.remaining_tokens == 1000

    s1 = mgr.consume("user-abc", 650)
    assert s1.used_tokens == 650
    assert s1.remaining_tokens == 350
    assert s1.allowed is True

    s2 = mgr.consume("user-abc", 400)
    assert s2.remaining_tokens == 0
    assert s2.allowed is False

    # Other users have independent budgets.
    assert mgr.check_available("user-xyz").remaining_tokens == 1000

    # Test Upstash REST pipeline path
    calls: list[list[object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cmds = json.loads(request.content.decode("utf-8"))
        calls.extend(cmds)
        if cmds[0][0] == "INCRBY":
            return httpx.Response(200, json=[{"result": 500}, {"result": 86000}])
        return httpx.Response(200, json=[{"result": 500}, {"result": 86000}])

    redis_mgr = TokenQuotaManager(
        daily_limit_tokens=15000,
        upstash_url="https://fake.upstash.io",
        upstash_token="upstash-tok",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    rs = redis_mgr.consume("user-redis", 500)
    assert rs.used_tokens == 500
    assert rs.remaining_tokens == 14500
    assert calls[0][0] == "INCRBY"


def test_two_tier_semantic_cache_exact_and_pinecone() -> None:
    assert normalize_cache_key("  What is the Grace Period?! ") == "what is the grace period"

    upserts: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/vectors/upsert":
            upserts.append(body)
            return httpx.Response(200, json={"upsertedCount": 1})
        if request.url.path == "/query":
            return httpx.Response(
                200,
                json={
                    "matches": [
                        {
                            "id": "cache::abc",
                            "score": 0.97,
                            "metadata": {
                                "cache_version": "v2",
                                "answer": "Grace period is 15 minutes [HR.pdf p.2].",
                                "sources_json": json.dumps(
                                    [
                                        {
                                            "chunk_id": "HR.pdf::p2::c0",
                                            "file": "HR.pdf",
                                            "page": 2,
                                            "snippet": "15 minutes grace period.",
                                            "score": 0.72,
                                        }
                                    ]
                                ),
                            },
                        }
                    ]
                },
            )
        return httpx.Response(404, json={})

    cache = TwoTierSemanticCache(
        pinecone_api_key="pc-key",
        index_host="https://example.pinecone.io",
        cache_version="v2",
        semantic_threshold=0.95,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    src = [SourceCitation(chunk_id="HR.pdf::p2::c0", file="HR.pdf", page=2, snippet="15 min", score=0.72)]
    cache.store(
        question="What is the grace period?",
        query_embedding=[0.5, 0.5],
        answer="Grace period is 15 minutes [HR.pdf p.2].",
        sources=src,
    )
    assert len(upserts) == 1

    exact = cache.lookup_exact("what is the grace period?!")
    assert exact is not None and exact.tier == "exact"

    sem = cache.lookup_semantic([0.5, 0.5])
    assert sem is not None and sem.tier == "semantic" and sem.similarity == 0.97


def test_prune_and_balance_contexts_preserves_multidoc_and_drops_noise() -> None:
    chunks = [
        RetrievedChunk(chunk_id="hr1", source_file="HR.pdf", page=6, text="A" * 400, score=0.72),
        RetrievedChunk(chunk_id="hr2", source_file="HR.pdf", page=6, text="B" * 400, score=0.71),
        RetrievedChunk(chunk_id="it1", source_file="IT.pdf", page=6, text="C" * 400, score=0.68),
        RetrievedChunk(chunk_id="noise", source_file="HR.pdf", page=8, text="D" * 400, score=0.55),
    ]
    pruned = prune_and_balance_contexts(
        chunks, max_chunks=3, score_gap=0.08, min_threshold=0.62, max_chars=1600
    )
    ids = [c.chunk_id for c in pruned]
    assert "hr1" in ids
    assert "it1" in ids  # multi-doc diversity kept
    assert "noise" not in ids  # dropped by score gap


def test_pipeline_cache_hit_and_fast_model_routing() -> None:
    llm_calls: list[str] = []

    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content(self, *, model: str, **kwargs: object) -> object:
            llm_calls.append(model)
            return SimpleNamespace(
                text=json.dumps({"answer": "15 minutes [HR.pdf p.2].", "found_in_context": True}),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=400, candidates_token_count=20, total_token_count=420
                ),
            )

    def pc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "id": "HR.pdf::p2::c0",
                        "score": 0.74,
                        "metadata": {"source_file": "HR.pdf", "page": 2, "text": "15 minutes grace."},
                    }
                ]
            },
        )

    retriever = PineconeRetriever(
        pinecone_api_key="pc-key",
        index_host="https://example.pinecone.io",
        http_client=httpx.Client(transport=httpx.MockTransport(pc_handler)),
    )
    cache = TwoTierSemanticCache(cache_version="v2")
    settings = Settings(
        _env_file=None,
        GOOGLE_API_KEY="g-key",
        GEMINI_MODEL="gemini-main",
        GEMINI_EMBED_MODEL="gemini-embed",
        GEMINI_FAST_MODEL="gemini-fast",
        PINECONE_API_KEY="pc-key",
        PINECONE_INDEX_HOST="https://example.pinecone.io",
        ENABLE_SEMANTIC_CACHE=True,
        LANGSMITH_TRACING=False,
    )
    fake_client = SimpleNamespace(models=FakeModels())

    # First call: miss -> routes to GEMINI_FAST_MODEL because single-doc score 0.74 >= 0.68.
    r1 = run_pipeline(
        "What is the grace period?",
        settings=settings,
        retriever=retriever,
        genai_client=fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
    )
    assert llm_calls == ["gemini-fast"]
    assert "fast_model_routed" in r1.flags
    assert r1.metadata["token_usage"]["total_tokens"] == 420

    # Second call with punctuation variation: Tier-1 exact cache hit -> 0 LLM calls!
    r2 = run_pipeline(
        "what is the grace period?!",
        settings=settings,
        retriever=retriever,
        genai_client=fake_client,  # type: ignore[arg-type]
        semantic_cache=cache,
    )
    assert llm_calls == ["gemini-fast"]
    assert "cache_hit" in r2.flags
    assert r2.metadata["cache_status"] == "exact"
    assert r2.metadata["token_usage"] == {}


def test_api_quota_endpoint_and_429_block() -> None:
    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(
                text=json.dumps({"answer": "20 days [HR.pdf p.3].", "found_in_context": True}),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=300, candidates_token_count=50, total_token_count=350
                ),
            )

    def pc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "id": "HR.pdf::p3::c0",
                        "score": 0.75,
                        "metadata": {"source_file": "HR.pdf", "page": 3, "text": "20 days leave."},
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        GOOGLE_API_KEY="g-key",
        GEMINI_MODEL="gemini-main",
        GEMINI_EMBED_MODEL="gemini-embed",
        PINECONE_API_KEY="pc-key",
        PINECONE_INDEX_HOST="https://example.pinecone.io",
        DAILY_TOKEN_QUOTA=300,
        ENABLE_SEMANTIC_CACHE=False,
        LANGSMITH_TRACING=False,
    )
    app = create_app(settings)
    app.state.retriever_override = PineconeRetriever(
        pinecone_api_key="pc-key",
        index_host="https://example.pinecone.io",
        http_client=httpx.Client(transport=httpx.MockTransport(pc_handler)),
    )
    app.state.genai_client_override = SimpleNamespace(models=FakeModels())

    chat_fn = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/chat")
    req = SimpleNamespace(headers={"x-user-id": "user-quota-test"}, client=None)
    resp = SimpleNamespace(headers={})

    first = chat_fn(ChatRequest(question="Annual leave?"), request=req, response=resp)
    assert first.metadata["quota"]["used_tokens"] == 350
    assert first.metadata["quota"]["generator_tokens_used"] == 350
    assert first.metadata["quota"]["embedding_tokens_used"] is None
    assert first.metadata["quota"]["combined_rag_tokens_used"] is None
    assert first.metadata["quota"]["quota_scope"] == "generator_only_embedding_unavailable"
    assert first.metadata["quota"]["remaining_tokens"] == 0
    assert resp.headers["X-Quota-Remaining"] == "0"

    second = chat_fn(ChatRequest(question="Annual leave again?"), request=req, response=resp)
    assert second.status_code == 429


def test_scenario_f_combined_rag_quota_and_idempotent_dedup() -> None:
    class VerifiedCountModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=14)

        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(
                text=json.dumps({"answer": "20 days [HR.pdf p.3].", "found_in_context": True}),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=628,
                    candidates_token_count=43,
                    thoughts_token_count=32,
                    total_token_count=703,
                ),
            )

    def pc_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "id": "HR.pdf::p3::c0",
                        "score": 0.75,
                        "metadata": {"source_file": "HR.pdf", "page": 3, "text": "20 days leave."},
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        GOOGLE_API_KEY="g-key",
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_EMBED_MODEL="gemini-embedding-001",
        PINECONE_API_KEY="pc-key",
        PINECONE_INDEX_HOST="https://example.pinecone.io",
        DAILY_TOKEN_QUOTA=15000,
        ENABLE_SEMANTIC_CACHE=False,
        LANGSMITH_TRACING=False,
    )
    app = create_app(settings)
    app.state.retriever_override = PineconeRetriever(
        pinecone_api_key="pc-key",
        index_host="https://example.pinecone.io",
        http_client=httpx.Client(transport=httpx.MockTransport(pc_handler)),
    )
    app.state.genai_client_override = SimpleNamespace(models=VerifiedCountModels())

    chat_fn = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/chat")
    req = SimpleNamespace(headers={"x-user-id": "user-rag-quota"}, client=None)
    resp = SimpleNamespace(headers={})

    res = chat_fn(ChatRequest(question="Annual leave?"), request=req, response=resp)
    q = res.metadata["quota"]
    assert q["embedding_tokens_used"] == 14
    assert q["generator_tokens_used"] == 703
    assert q["combined_rag_tokens_used"] == 717
    assert q["used_tokens"] == 717
    assert q["quota_scope"] == "combined_rag"
    assert q["remaining_tokens"] == 15000 - 717
    assert resp.headers["X-Quota-Used"] == "717"
    assert resp.headers["X-Quota-Generator-Used"] == "703"
    assert resp.headers["X-Quota-Embedding-Used"] == "14"

    # Re-consuming duplicate records or same request_id must never double count
    mgr: TokenQuotaManager = app.state.quota_manager
    dup_status = mgr.consume_usage(
        "user-rag-quota",
        api_usage_records=res.metadata["api_usage_records"] * 2,
        token_usage=res.metadata["token_usage"],
        request_id=res.metadata["request_id"],
    )
    assert dup_status.used_tokens == 717

    # Failed /api/chat after consuming embedding(14) + generator(500) must still debit verified tokens
    import pytest

    class FailingAfterGenModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=14)

        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(
                text='{"truncated": true',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=200,
                    candidates_token_count=40,
                    thoughts_token_count=10,
                    total_token_count=250,
                ),
            )

    app.state.genai_client_override = SimpleNamespace(models=FailingAfterGenModels())
    with pytest.raises(RuntimeError):
        chat_fn(
            ChatRequest(question="Will fail after 2 attempts"),
            request=SimpleNamespace(headers={"x-user-id": "user-failed-quota"}, client=None),
            response=SimpleNamespace(headers={}),
        )
    failed_quota = mgr.check_available("user-failed-quota")
    # 14 embedding + 250 * 2 generator attempts = 514 tokens verified consumed before 500 error
    assert failed_quota.used_tokens == 514
    assert failed_quota.embedding_tokens_used == 14
    assert failed_quota.generator_tokens_used == 500
    assert failed_quota.combined_rag_tokens_used == 514
