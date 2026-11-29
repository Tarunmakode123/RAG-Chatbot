"""Unit tests for LangSmith & Gemini token accounting, reconciliation, pricing, and /api/metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from api.index import create_app
from src.rag.analytics import (
    deduplicate_api_usage_records,
    estimate_cost_usd,
    fetch_analytics_snapshot,
    merge_and_deduplicate_runs,
    reconcile_generator_tokens,
    summarize_normalized_runs,
)
from src.rag.config import Settings
from src.rag.llm import _extract_token_usage
from src.rag.pricing import ModelPricing, calculate_api_call_cost, get_model_pricing
from src.rag.retriever import embed_query_with_usage


def test_estimate_cost_and_summarize_runs() -> None:
    cost = estimate_cost_usd(1_000_000, 500_000, input_cost_per_1m=0.15, output_cost_per_1m=0.60)
    assert cost == 0.45

    records = [
        {
            "run_id": "r1",
            "request_id": "r1",
            "timestamp": "2026-01-01T00:00:00Z",
            "latency_ms": 1000.0,
            "prompt_tokens": 800,
            "output_tokens": 100,
            "reasoning_tokens": 0,
            "total_tokens": 900,
            "embedding_calls": 1,
            "embedding_tokens": 0,
            "llm_calls": 1,
            "error": False,
            "blocked": False,
            "quota_blocked": False,
            "cache_status": "miss",
            "flags": [],
            "tags": ["experiment:v1-baseline"],
            "thumbs_score": 1.0,
            "faithfulness_score": 0.9,
            "relevancy_score": 0.95,
        },
        {
            "run_id": "r2",
            "request_id": "r2",
            "timestamp": "2026-01-01T00:01:00Z",
            "latency_ms": 20.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "llm_calls": 0,
            "error": False,
            "blocked": False,
            "quota_blocked": False,
            "cache_status": "semantic",
            "flags": ["cache_hit"],
            "tags": ["experiment:v2-advanced"],
            "thumbs_score": 1.0,
            "faithfulness_score": 1.0,
            "relevancy_score": 0.9,
        },
    ]
    summary = summarize_normalized_runs(records)
    assert summary["total_runs"] == 2
    assert summary["total_tokens"] == 900
    assert summary["avg_tokens_per_query"] == 450.0
    assert summary["cache_hits"] == 1
    assert summary["cache_hit_rate"] == 0.5
    assert summary["thumbs_up_rate"] == 1.0
    assert summary["avg_faithfulness"] == 0.95


def test_scenario_1_and_2_normal_gemini_and_rag_reconciliation() -> None:
    # Scenario 1: Prompt=544, Visible=61, Reasoning=90, Generator total=695
    with_thoughts = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=544,
            candidates_token_count=61,
            thoughts_token_count=90,
            total_token_count=695,
            tool_use_prompt_token_count=0,
            cached_content_token_count=100,
            prompt_tokens_details=[SimpleNamespace(modality="TEXT", token_count=544)],
            candidates_tokens_details=[SimpleNamespace(modality="TEXT", token_count=61)],
        )
    )
    parsed = _extract_token_usage(with_thoughts)
    assert parsed["prompt_tokens"] == 544
    assert parsed["output_tokens"] == 61
    assert parsed["reasoning_tokens"] == 90
    assert parsed["total_tokens"] == 695
    assert parsed["cached_content_tokens"] == 100
    assert parsed["prompt_tokens_details"] == {"TEXT": 544}
    assert parsed["candidates_tokens_details"] == {"TEXT": 61}
    assert parsed["raw_usage_metadata"]["thoughts_token_count"] == 90

    recon = reconcile_generator_tokens(
        prompt_tokens=parsed["prompt_tokens"],
        visible_output_tokens=parsed["output_tokens"],
        reasoning_tokens=parsed["reasoning_tokens"],
        api_reported_total=parsed["total_tokens"],
        tool_use_prompt_tokens=parsed["tool_use_prompt_tokens"],
    )
    assert recon["status"] == "matched"
    assert recon["locally_calculated_total"] == 695
    assert recon["difference"] == 0

    # Scenario 2: RAG request with Embedding=10 + Generator=695 -> Combined=705
    rag_summary = summarize_normalized_runs(
        [
            {
                "request_id": "req-1",
                "run_id": "req-1",
                "conversation_id": "conv-1",
                "latency_ms": 1950.0,
                "embedding_calls": 1,
                "embedding_tokens": 10,
                "llm_calls": 1,
                "prompt_tokens": 544,
                "output_tokens": 61,
                "reasoning_tokens": 90,
                "total_tokens": 695,
                "error": False,
                "blocked": False,
                "quota_blocked": False,
                "cache_status": "miss",
                "flags": [],
                "tags": [],
                "thumbs_score": None,
                "faithfulness_score": None,
                "relevancy_score": None,
            }
        ]
    )
    assert rag_summary["embedding_tokens"] == 10
    assert rag_summary["total_generator_tokens"] == 695
    assert rag_summary["total_rag_tokens"] == 705
    assert rag_summary["reconciliation"]["status"] == "matched"


def test_scenario_3_missing_reasoning_and_embedding_metadata_not_fabricated() -> None:
    # Missing thoughts_token_count must stay None (no subtraction), preserve total=695, mark incomplete
    missing_thoughts = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=544,
            candidates_token_count=61,
            total_token_count=695,
        )
    )
    parsed = _extract_token_usage(missing_thoughts)
    assert parsed["reasoning_tokens"] is None
    assert parsed["total_tokens"] == 695

    recon = reconcile_generator_tokens(
        prompt_tokens=parsed["prompt_tokens"],
        visible_output_tokens=parsed["output_tokens"],
        reasoning_tokens=parsed["reasoning_tokens"],
        api_reported_total=parsed["total_tokens"],
    )
    assert recon["status"] == "incomplete_metadata"
    assert recon["api_reported_total"] == 695
    assert recon["locally_calculated_total"] is None
    assert recon["difference"] is None

    # Embedding with no usage_metadata and no count_tokens -> None (never ceil(len/4))
    class NoCountModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

    _, emb_usage = embed_query_with_usage(
        "How do I report an IT security incident?",
        api_key="g-key",
        model="gemini-embedding-001",
        client=SimpleNamespace(models=NoCountModels()),  # type: ignore[arg-type]
    )
    assert emb_usage["embedding_tokens"] is None
    assert emb_usage["token_source"] == "unavailable"

    # Mixed runs where one retrieval call lacked embedding_tokens must mark combined RAG incomplete
    mixed_missing_rag = summarize_normalized_runs(
        [
            {
                "request_id": "m1",
                "embedding_calls": 1,
                "embedding_tokens": None,
                "llm_calls": 1,
                "prompt_tokens": 544,
                "output_tokens": 61,
                "reasoning_tokens": None,
                "total_tokens": 695,
                "error": False,
            },
            {
                "request_id": "m2",
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "llm_calls": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "error": False,
            },
        ]
    )
    assert mixed_missing_rag["embedding_tokens"] is None
    assert mixed_missing_rag["total_rag_tokens"] is None
    assert mixed_missing_rag["avg_total_rag_tokens_per_query"] is None
    assert mixed_missing_rag["avg_generator_tokens_per_query"] == 347.5
    assert mixed_missing_rag["reconciliation"]["status"] == "incomplete_metadata"


def test_scenario_4_duplicate_synchronization_prevented() -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    ls_run = SimpleNamespace(
        id="run-dup-1",
        url="https://smith.langchain.com/o/org/projects/p/proj/r/run-dup-1",
        start_time=t0,
        end_time=t0 + timedelta(milliseconds=900),
        error=None,
        tags=[],
        feedback_stats={},
        extra={
            "metadata": {
                "request_id": "req-dup-1",
                "conversation_id": "conv-a",
                "model_used": "gemini-2.5-flash",
                "token_usage": {
                    "embedding_calls": 1,
                    "embedding_tokens": 10,
                    "prompt_tokens": 544,
                    "output_tokens": 61,
                    "reasoning_tokens": 90,
                    "total_tokens": 695,
                    "llm_calls": 1,
                },
                "cache_status": "miss",
                "user_hash": "u1",
            }
        },
        outputs={},
    )
    direct_gemini = [
        {
            "request_id": "req-dup-1",
            "user_id": "u1",
            "conversation_id": "conv-a",
            "provider": "google",
            "model": "gemini-embedding-001",
            "api_call_type": "embedding",
            "attempt_number": 1,
            "normalized_tokens": {"embedding_tokens": 10},
        },
        {
            "request_id": "req-dup-1",
            "user_id": "u1",
            "conversation_id": "conv-a",
            "provider": "google",
            "model": "gemini-2.5-flash",
            "api_call_type": "generator",
            "attempt_number": 1,
            "normalized_tokens": {
                "prompt_tokens": 544,
                "output_tokens": 61,
                "reasoning_tokens": 90,
                "total_tokens": 695,
            },
        },
    ]
    deduped_calls = deduplicate_api_usage_records(direct_gemini + direct_gemini)
    assert len(deduped_calls) == 2

    merged_runs = merge_and_deduplicate_runs([ls_run], direct_gemini)
    summary = summarize_normalized_runs(merged_runs)
    assert summary["total_user_queries"] == 1
    assert summary["total_embedding_api_calls"] == 1
    assert summary["total_generator_api_calls"] == 1
    assert summary["total_api_calls"] == 2
    assert summary["total_rag_tokens"] == 705


def test_scenario_5_multiple_queries_exact_averages() -> None:
    # 4 user queries across 2 conversations: 1 RAG run (10 + 695 = 705) + 3 cached/blocked 0-token runs
    records = [
        {
            "request_id": "q1",
            "conversation_id": "conv-1",
            "latency_ms": 2000.0,
            "embedding_calls": 1,
            "embedding_tokens": 10,
            "llm_calls": 1,
            "prompt_tokens": 544,
            "output_tokens": 61,
            "reasoning_tokens": 90,
            "total_tokens": 695,
            "error": False,
            "blocked": False,
            "quota_blocked": False,
            "cache_status": "miss",
        },
        *[
            {
                "request_id": f"q{idx}",
                "conversation_id": "conv-2",
                "latency_ms": 50.0,
                "embedding_calls": 0,
                "embedding_tokens": 0,
                "llm_calls": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "error": False,
                "blocked": False,
                "quota_blocked": False,
                "cache_status": "exact",
            }
            for idx in (2, 3, 4)
        ],
    ]
    summary = summarize_normalized_runs(records)
    assert summary["total_user_queries"] == 4
    assert summary["total_conversations"] == 2
    assert summary["total_generator_tokens"] == 695
    assert summary["total_rag_tokens"] == 705
    # Exact 2-decimal averages matching spec: 695/4 = 173.75 and 705/4 = 176.25
    assert summary["avg_generator_tokens_per_query"] == 173.75
    assert summary["avg_total_rag_tokens_per_query"] == 176.25


def test_scenario_6_pricing_catalog_cached_and_no_reasoning_double_charge() -> None:
    flash = get_model_pricing("gemini-2.5-flash")
    assert flash is not None
    assert flash.provider == "google"

    # Non-cached input: 544 - 200 = 344 @ 0.15/1M; Cached: 200 @ 0.0375/1M
    # Output + Reasoning: (61 + 90) = 151 billed ONCE @ 0.60/1M
    gen_cost = calculate_api_call_cost(
        model_name="gemini-2.5-flash",
        api_call_type="generator",
        prompt_tokens=544,
        visible_output_tokens=61,
        reasoning_tokens=90,
        cached_content_tokens=200,
    )
    assert gen_cost["cost_status"] == "complete"
    assert gen_cost["billable_non_cached_input_tokens"] == 344
    assert gen_cost["billable_cached_input_tokens"] == 200
    assert gen_cost["billable_output_tokens"] == 151
    expected_in = (344 / 1_000_000) * 0.15 + (200 / 1_000_000) * 0.0375
    expected_out = (151 / 1_000_000) * 0.60
    assert gen_cost["generator_input_cost_usd"] == round(expected_in, 8)
    assert gen_cost["generator_output_cost_usd"] == round(expected_out, 8)

    # Model where reasoning is already included inside visible output -> never charge reasoning twice
    included_pricing = ModelPricing(
        provider="google",
        model_name="custom-included",
        model_role="generator",
        pricing_tier="standard",
        input_price_per_1m=0.20,
        output_price_per_1m=0.80,
        reasoning_pricing_treatment="included_in_output",
        cached_input_price_per_1m=None,
        effective_date="2025-05-01",
    )
    inc_cost = calculate_api_call_cost(
        model_name="custom-included",
        api_call_type="generator",
        prompt_tokens=100,
        visible_output_tokens=50,
        reasoning_tokens=40,
        pricing=included_pricing,
    )
    assert inc_cost["billable_output_tokens"] == 50

    # Embedding pricing uses embedding entry cleanly
    emb_cost = calculate_api_call_cost(
        model_name="gemini-embedding-001",
        api_call_type="embedding",
        embedding_tokens=10,
    )
    assert emb_cost["embedding_cost_usd"] == round((10 / 1_000_000) * 0.15, 8)

    # Unknown model -> explicit pricing_unavailable (never cross-substitute!)
    unknown_cost = calculate_api_call_cost(
        model_name="unknown-model-xyz",
        api_call_type="generator",
        prompt_tokens=100,
        visible_output_tokens=20,
        reasoning_tokens=10,
    )
    assert unknown_cost["cost_status"] == "pricing_unavailable"
    assert unknown_cost["total_cost_usd"] is None


def test_scenario_7_failed_and_retried_requests_do_not_inflate_success() -> None:
    records = [
        {
            "request_id": "ok-retry",
            "conversation_id": "c1",
            "latency_ms": 1200.0,
            "embedding_calls": 1,
            "embedding_tokens": 10,
            "llm_calls": 2,
            "llm_retries": 1,
            "prompt_tokens": 544,
            "output_tokens": 61,
            "reasoning_tokens": 90,
            "total_tokens": 695,
            "error": False,
        },
        {
            "request_id": "failed-1",
            "conversation_id": "c1",
            "latency_ms": 800.0,
            "embedding_calls": 1,
            "embedding_tokens": 10,
            "llm_calls": 1,
            "llm_retries": 0,
            "prompt_tokens": 100,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 100,
            "error": True,
        },
    ]
    summary = summarize_normalized_runs(records)
    assert summary["total_user_queries"] == 2
    assert summary["total_successful_requests"] == 1
    assert summary["total_failed_requests"] == 1
    assert summary["total_embedding_api_calls"] == 2
    assert summary["total_generator_api_calls"] == 3
    assert summary["total_api_calls"] == 5
    assert summary["llm_retries"] == 1


def test_fetch_analytics_snapshot_from_mock_langsmith(
    tmp_path: Path, monkeypatch
) -> None:
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    fake_runs = [
        SimpleNamespace(
            id="run-1111",
            url="https://smith.langchain.com/o/org/projects/p/proj/r/run-1111",
            start_time=t0,
            end_time=t0 + timedelta(milliseconds=500),
            error=None,
            tags=["env:prod", "experiment:v1-baseline"],
            feedback_stats={"user_thumbs": {"avg": 1.0}},
            extra={
                "metadata": {
                    "request_id": "run-1111",
                    "conversation_id": "conv-test-1",
                    "token_usage": {
                        "embedding_tokens": 11,
                        "prompt_tokens": 544,
                        "output_tokens": 61,
                        "reasoning_tokens": 90,
                        "total_tokens": 695,
                        "llm_retries": 1,
                    },
                    "retrieval_stats": {
                        "raw_chunks": 6,
                        "kept_chunks": 3,
                        "best_score": 0.78,
                        "avg_score": 0.71,
                    },
                    "model_used": "gemini-2.5-flash",
                    "flags": ["context_pruned"],
                    "cache_status": "miss",
                    "user_hash": "user-hash-01",
                }
            },
            outputs={},
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
        )
    ]

    class FakeClient:
        def read_project(self, **kwargs: object):
            return SimpleNamespace(url="https://smith.langchain.com/o/org/projects/p/proj")

        def list_runs(self, **kwargs: object):
            return iter(fake_runs)

    monkeypatch.setattr("src.rag.analytics.get_langsmith_client", lambda cfg: FakeClient())
    monkeypatch.setattr("src.rag.analytics.BENCHMARK_DIR", tmp_path)

    settings = Settings(
        _env_file=None,
        LANGSMITH_API_KEY="ls-test",
        LANGSMITH_PROJECT="brightwave-test",
    )
    payload = fetch_analytics_snapshot(settings=settings, hours=24, bypass_cache=True)
    assert payload["langsmith_connected"] is True
    assert payload["live_summary"]["total_runs"] == 1
    assert payload["live_summary"]["total_conversations"] == 1
    assert payload["live_summary"]["embedding_tokens"] == 11
    assert payload["live_summary"]["prompt_tokens"] == 544
    assert payload["live_summary"]["output_tokens"] == 61
    assert payload["live_summary"]["reasoning_tokens"] == 90
    assert payload["live_summary"]["total_rag_tokens"] == 706
    assert payload["live_summary"]["reconciliation"]["status"] == "matched"
    assert "gemini-2.5-flash" in payload["pricing_catalog"]

    app = create_app(settings)
    metrics_fn = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/metrics")
    api_res = metrics_fn(hours=24, refresh=True)
    assert api_res["live_summary"]["total_runs"] == 1
    assert api_res["live_summary"]["reasoning_tokens"] == 90


def test_embed_query_with_usage_tracks_count_tokens() -> None:
    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=11)

    vec, usage = embed_query_with_usage(
        "How do I report an IT security incident?",
        api_key="g-key",
        model="gemini-embedding-001",
        client=SimpleNamespace(models=FakeModels()),  # type: ignore[arg-type]
    )
    assert vec == [0.1, 0.2]
    assert usage["embedding_calls"] == 1
    assert usage["embedding_tokens"] == 11
    assert usage["token_source"] == "gemini_count_tokens"
