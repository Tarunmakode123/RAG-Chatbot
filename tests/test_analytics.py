"""Unit tests for LangSmith & Gemini token accounting, reconciliation, pricing, and /api/metrics."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from api.index import create_app
from src.rag.analytics import (
    classify_budget_outlook,
    deduplicate_api_usage_records,
    estimate_cost_usd,
    fetch_analytics_snapshot,
    _extract_run_fields,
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
    retrieval_summary = summarize_normalized_runs([
        {
            "run_id": "retrieval-1",
            "request_id": "retrieval-1",
            "timestamp": "2026-01-01T00:00:00Z",
            "latency_ms": 10.0,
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
            "cache_status": "miss",
            "flags": [],
            "tags": [],
            "thumbs_score": None,
            "faithfulness_score": None,
            "relevancy_score": None,
            "best_score": 0.91,
            "avg_chunk_score": 0.82,
            "raw_chunks": 3,
            "kept_chunks": 2,
            "raw_chunk_scores": [0.91, 0.82, 0.73],
            "kept_chunk_scores": [0.91, 0.82],
        }
    ])
    assert retrieval_summary["retrieval_score_distribution"][0]["count"] == 1
    assert retrieval_summary["chunk_score_distribution"][0]["count"] == 1
    assert retrieval_summary["chunk_score_distribution"][1]["count"] == 1
    assert retrieval_summary["chunk_score_sample_count"] == 3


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
    flash = get_model_pricing("gemini-2.5-flash", pricing_tier="standard")
    assert flash is not None
    assert flash.provider == "google"
    assert flash.input_price_per_1m == 0.30
    assert flash.output_price_per_1m == 2.50
    assert flash.cached_input_price_per_1m == 0.03

    # Non-cached input: 544 - 200 = 344 @ 0.30/1M; Cached: 200 @ 0.03/1M
    # Output + Reasoning: (61 + 90) = 151 billed ONCE @ 2.50/1M
    gen_cost = calculate_api_call_cost(
        model_name="gemini-2.5-flash",
        api_call_type="generator",
        prompt_tokens=544,
        visible_output_tokens=61,
        reasoning_tokens=90,
        cached_content_tokens=200,
        pricing_tier="standard",
    )
    assert gen_cost["cost_status"] == "complete"
    assert gen_cost["pricing_tier"] == "standard"
    assert gen_cost["effective_date"] == "2025-06-17"
    assert gen_cost["verified_billing_cost_usd"] is None
    assert gen_cost["billable_non_cached_input_tokens"] == 344
    assert gen_cost["billable_cached_input_tokens"] == 200
    assert gen_cost["billable_output_tokens"] == 151
    expected_in = (344 / 1_000_000) * 0.30 + (200 / 1_000_000) * 0.03
    expected_out = (151 / 1_000_000) * 2.50
    assert gen_cost["generator_input_cost_usd"] == round(expected_in, 8)
    assert gen_cost["generator_output_cost_usd"] == round(expected_out, 8)

    # Free tier actual expenditure must be $0.0 while separately preserving Standard Paid counterfactual
    free_cost = calculate_api_call_cost(
        model_name="gemini-2.5-flash",
        api_call_type="generator",
        prompt_tokens=544,
        visible_output_tokens=61,
        reasoning_tokens=90,
        cached_content_tokens=200,
        pricing_tier="free",
    )
    assert free_cost["pricing_tier"] == "free"
    assert free_cost["total_cost_usd"] == 0.0
    assert free_cost["verified_billing_cost_usd"] is None
    assert free_cost["paid_tier_estimated_cost_usd"] == round(expected_in + expected_out, 8)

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

    class FakeRuns:
        query_kwargs: dict[str, object] = {}

        async def query(self, **kwargs: object):
            self.query_kwargs = kwargs
            for run in fake_runs:
                yield run

    class FakeClient:
        def __init__(self) -> None:
            self.runs = FakeRuns()

        async def aread_project(self, **kwargs: object):
            return SimpleNamespace(
                id="00000000-0000-0000-0000-000000000001",
                url="https://smith.langchain.com/o/org/projects/p/proj",
            )

    monkeypatch.setattr("src.rag.analytics.BENCHMARK_DIR", tmp_path)

    settings = Settings(
        _env_file=None,
        LANGSMITH_API_KEY="ls-test",
        LANGSMITH_PROJECT="brightwave-test",
    )
    fake_client = FakeClient()
    monkeypatch.setattr("src.rag.analytics.get_langsmith_client", lambda cfg: fake_client)
    payload = asyncio.run(
        fetch_analytics_snapshot(settings=settings, hours=24, bypass_cache=True)
    )
    assert fake_client.runs.query_kwargs["project_ids"] == [
        "00000000-0000-0000-0000-000000000001"
    ]
    assert fake_client.runs.query_kwargs["is_root"] is True
    assert fake_client.runs.query_kwargs["page_size"] == 100
    assert "min_start_time" in fake_client.runs.query_kwargs
    assert "OUTPUTS" in fake_client.runs.query_kwargs["selects"]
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
    api_res = asyncio.run(metrics_fn(hours=24, refresh=True))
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


def _make_captured_ls_client(monkeypatch):
    """Create an offline LangSmith Client recording root & child runs created during run_pipeline."""
    from langsmith import Client

    from src.rag.logging_utils import sanitize_langsmith_payload

    runs_by_id: dict[str, dict[str, object]] = {}

    def _create_run(self, **kw: object) -> None:
        rid = str(kw.get("id"))
        runs_by_id[rid] = dict(kw)

    def _update_run(self, run_id: object, *args: object, **kw: object) -> None:
        rid = str(run_id)
        existing = runs_by_id.setdefault(rid, {"id": rid})
        for key, val in kw.items():
            if key == "extra" and isinstance(val, dict) and isinstance(existing.get("extra"), dict):
                merged_extra = dict(existing["extra"])  # type: ignore[arg-type]
                if isinstance(val.get("metadata"), dict) and isinstance(merged_extra.get("metadata"), dict):
                    merged_meta = dict(merged_extra["metadata"])
                    merged_meta.update(val["metadata"])
                    merged_extra["metadata"] = merged_meta
                else:
                    merged_extra.update(val)
                existing["extra"] = merged_extra
            else:
                existing[key] = val

    def _multipart_ingest(self, *args: object, **kw: object) -> None:
        for batch_key in ("create", "update"):
            items = kw.get(batch_key) or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id"))
                if batch_key == "create":
                    _create_run(self, **item)
                else:
                    _update_run(self, rid, **item)

    real_ls = Client(
        api_key="ls-test-key",
        auto_batch_tracing=False,
        info={},
        anonymizer=sanitize_langsmith_payload,
        hide_inputs=sanitize_langsmith_payload,
        hide_outputs=sanitize_langsmith_payload,
    )
    monkeypatch.setattr(Client, "create_run", _create_run)
    monkeypatch.setattr(Client, "update_run", _update_run)
    monkeypatch.setattr(Client, "multipart_ingest", _multipart_ingest)
    monkeypatch.setattr(Client, "flush", lambda self: None)
    monkeypatch.setattr("src.rag.graph.get_langsmith_client", lambda cfg: real_ls)
    return runs_by_id


def _mock_retriever(score: float = 0.88):
    import httpx

    from src.rag.retriever import PineconeRetriever

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "id": "Brightwave_HR_Policy_Handbook.pdf::p3::c0",
                        "score": score,
                        "metadata": {
                            "source_file": "Brightwave_HR_Policy_Handbook.pdf",
                            "page": 3,
                            "text": "Employees receive 12 casual leave days per year.",
                        },
                    }
                ]
            },
        )

    return PineconeRetriever(
        pinecone_api_key="pc-test",
        index_host="https://example-index.svc.pinecone.io",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _ns_run_from_dict(raw: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(
        id=raw.get("id"),
        url="",
        start_time=raw.get("start_time"),
        end_time=raw.get("end_time"),
        error=raw.get("error"),
        tags=raw.get("tags") or [],
        feedback_stats={},
        extra=raw.get("extra") or {},
        outputs=raw.get("outputs") or {},
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
    )


def test_scenario_a_through_g_telemetry_pricing_and_langsmith(monkeypatch) -> None:
    import json

    import pytest

    from src.rag.cache import TwoTierSemanticCache
    from src.rag.graph import run_pipeline
    from src.rag.llm import LLMGenerationError

    settings_free = Settings(
        _env_file=None,
        GOOGLE_API_KEY="g-test",
        GEMINI_MODEL="gemini-2.5-flash",
        GEMINI_EMBED_MODEL="gemini-embedding-001",
        PINECONE_API_KEY="pc-test",
        PINECONE_INDEX_HOST="https://example-index.svc.pinecone.io",
        SIMILARITY_THRESHOLD=0.5,
        ENABLE_SEMANTIC_CACHE=False,
        LANGSMITH_TRACING=True,
        LANGSMITH_API_KEY="ls-test-key",
        GEMINI_PRICING_TIER="free",
    )

    # Scenario A: Successful request -> embedding(14) + generator(703) = 717 RAG tokens
    class OkModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=14)

        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "answer": "12 days [Brightwave_HR_Policy_Handbook.pdf p.3].",
                        "found_in_context": True,
                    }
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=628,
                    candidates_token_count=43,
                    thoughts_token_count=32,
                    total_token_count=703,
                ),
            )

    res_a = run_pipeline(
        "How many casual leave days?",
        settings=settings_free,
        retriever=_mock_retriever(),
        genai_client=SimpleNamespace(models=OkModels()),  # type: ignore[arg-type]
        conversation_id="conv-a",
        request_id="req-a",
    )
    assert res_a.metadata["token_usage"]["total_tokens"] == 703
    assert res_a.metadata["token_usage"]["embedding_tokens"] == 14
    assert len(res_a.metadata["api_usage_records"]) == 2
    norm_a = merge_and_deduplicate_runs([], res_a.metadata["api_usage_records"], settings=settings_free)
    sum_a = summarize_normalized_runs(norm_a, pricing_tier="free")
    assert sum_a["total_generator_tokens"] == 703
    assert sum_a["embedding_tokens"] == 14
    assert sum_a["total_rag_tokens"] == 717
    assert sum_a["reconciliation"]["status"] == "matched"
    # Scenario E (Free vs Standard Paid independently)
    assert sum_a["estimated_cost_usd"] == 0.0
    assert sum_a["verified_billing_cost_usd"] is None
    assert sum_a["paid_tier_estimated_cost_usd"] == 0.000378  # 14*0.15 + 628*0.30 + 75*2.50 per 1M
    sum_a_paid = summarize_normalized_runs(norm_a, pricing_tier="standard")
    assert sum_a_paid["estimated_cost_usd"] == 0.000378

    # Scenario B: Gemini returns token usage, then downstream stage (semantic cache store) fails!
    runs_b = _make_captured_ls_client(monkeypatch)

    class FailingCache(TwoTierSemanticCache):
        def store(self, **kwargs: object) -> None:
            raise RuntimeError("Upstash Redis write timeout")

    with pytest.raises(RuntimeError, match="Redis write timeout"):
        run_pipeline(
            "How many casual leave days?",
            settings=settings_free.model_copy(update={"ENABLE_SEMANTIC_CACHE": True}),
            retriever=_mock_retriever(),
            genai_client=SimpleNamespace(models=OkModels()),  # type: ignore[arg-type]
            semantic_cache=FailingCache(cache_version="v2"),
            conversation_id="conv-b",
            request_id="req-b",
        )
    root_b_raw = next(r for r in runs_b.values() if r.get("name") == "brightwave_rag_chat")
    assert root_b_raw.get("error")
    root_b_ns = _ns_run_from_dict(root_b_raw)
    norm_b = merge_and_deduplicate_runs([root_b_ns], settings=settings_free)
    sum_b = summarize_normalized_runs(norm_b, pricing_tier="standard")
    assert sum_b["total_user_queries"] == 1
    assert sum_b["total_successful_requests"] == 0
    assert sum_b["total_failed_requests"] == 1
    assert sum_b["embedding_tokens"] == 14
    assert sum_b["total_generator_tokens"] == 703
    assert sum_b["total_rag_tokens"] == 717
    assert sum_b["reconciliation"]["status"] == "matched"

    # Scenario C: Gemini fails BEFORE returning usage_metadata -> marked unavailable, zero fabrication
    runs_c = _make_captured_ls_client(monkeypatch)

    class PreResponseFailModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=14)

        def generate_content(self, **kwargs: object) -> object:
            raise ConnectionError("503 Gemini upstream timeout")

    with pytest.raises(LLMGenerationError) as exc_c:
        run_pipeline(
            "What is the IT password rule?",
            settings=settings_free,
            retriever=_mock_retriever(),
            genai_client=SimpleNamespace(models=PreResponseFailModels()),  # type: ignore[arg-type]
            conversation_id="conv-c",
            request_id="req-c",
        )
    assert len(exc_c.value.attempt_records) == 2
    assert exc_c.value.attempt_records[0]["usage_available"] is False
    assert exc_c.value.attempt_records[0]["error_type"] == "ConnectionError"
    root_c_raw = next(r for r in runs_c.values() if r.get("name") == "brightwave_rag_chat")
    norm_c = merge_and_deduplicate_runs([_ns_run_from_dict(root_c_raw)], settings=settings_free)
    sum_c = summarize_normalized_runs(norm_c, pricing_tier="standard")
    assert sum_c["total_user_queries"] == 1
    assert sum_c["total_failed_requests"] == 1
    assert sum_c["total_generator_api_calls"] == 2
    assert sum_c["llm_retries"] == 1
    assert sum_c["generator_metadata_complete"] is False
    assert sum_c["reconciliation"]["status"] == "incomplete_metadata"
    assert sum_c["reconciliation"]["api_reported_total"] is None
    assert sum_c["cost_status"] == "incomplete_metadata"
    assert sum_c["generator_input_cost_usd"] is None

    # Scenario D + G: Retry (Attempt 1 fails with usage, Attempt 2 succeeds) + LangSmith dedup
    runs_d = _make_captured_ls_client(monkeypatch)

    class RetryModels:
        def __init__(self) -> None:
            self.calls = 0

        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def count_tokens(self, **kwargs: object) -> object:
            return SimpleNamespace(total_tokens=14)

        def generate_content(self, **kwargs: object) -> object:
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    text='{"answer": "truncated...',
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=500,
                        candidates_token_count=100,
                        thoughts_token_count=40,
                        total_token_count=640,
                    ),
                )
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "answer": "12 days [Brightwave_HR_Policy_Handbook.pdf p.3].",
                        "found_in_context": True,
                    }
                ),
                usage_metadata=SimpleNamespace(
                    prompt_token_count=500,
                    candidates_token_count=40,
                    thoughts_token_count=20,
                    total_token_count=560,
                ),
            )

    res_d = run_pipeline(
        "Casual leave?",
        settings=settings_free,
        retriever=_mock_retriever(),
        genai_client=SimpleNamespace(models=RetryModels()),  # type: ignore[arg-type]
        conversation_id="conv-d",
        request_id="req-d",
    )
    gen_recs = [r for r in res_d.metadata["api_usage_records"] if r["api_call_type"] == "generator"]
    assert [r["attempt_number"] for r in gen_recs] == [1, 2]
    assert [r["request_status"] for r in gen_recs] == ["error", "retried"]
    root_d_raw = next(r for r in runs_d.values() if r.get("name") == "brightwave_rag_chat")
    # Merge LangSmith trace + duplicate direct Gemini SDK records + failed Scenario B run
    merged_dg = merge_and_deduplicate_runs(
        [_ns_run_from_dict(root_d_raw), _ns_run_from_dict(root_b_raw)],
        res_d.metadata["api_usage_records"] + root_b_raw["extra"]["metadata"]["api_usage_records"],  # type: ignore[index]
        settings=settings_free,
    )
    sum_dg = summarize_normalized_runs(merged_dg, pricing_tier="standard")
    assert sum_dg["total_user_queries"] == 2
    assert sum_dg["total_successful_requests"] == 1
    assert sum_dg["total_failed_requests"] == 1
    assert sum_dg["total_embedding_api_calls"] == 2
    assert sum_dg["total_generator_api_calls"] == 3  # 2 attempts on req-d + 1 on req-b
    assert sum_dg["llm_retries"] == 1
    assert sum_dg["total_generator_tokens"] == 640 + 560 + 703
    assert sum_dg["embedding_tokens"] == 28
    assert sum_dg["reconciliation"]["status"] == "matched"


def test_persisted_provider_records_aggregate_into_one_request_with_missing_reasoning() -> None:
    persisted = [
        {
            "request_id": "prod-req-1",
            "conversation_id": "prod-conv-1",
            "provider": "google",
            "model": "gemini-2.5-flash",
            "api_call_type": "generator",
            "attempt_number": 1,
            "request_status": "success",
            "normalized_tokens": {
                "prompt_tokens": 509,
                "output_tokens": 48,
                "reasoning_tokens": None,
                "total_tokens": 557,
            },
            "raw_usage_metadata": {
                "prompt_token_count": 509,
                "candidates_token_count": 48,
                "thoughts_token_count": None,
                "total_token_count": 557,
            },
            "timestamp": "2026-12-02T15:48:03+00:00",
            "user_id": "user-hash",
        },
        {
            "request_id": "prod-req-1",
            "conversation_id": "prod-conv-1",
            "provider": "google",
            "model": "gemini-embedding-001",
            "api_call_type": "embedding",
            "attempt_number": 1,
            "request_status": "success",
            "normalized_tokens": {
                "embedding_tokens": 10,
                "token_source": "gemini_count_tokens",
            },
            "timestamp": "2026-12-02T15:48:01+00:00",
            "user_id": "user-hash",
        },
    ]

    merged = merge_and_deduplicate_runs([], persisted)
    assert len(merged) == 1
    assert merged[0]["embedding_tokens"] == 10
    assert merged[0]["total_tokens"] == 557
    assert merged[0]["combined_total_tokens"] == 567
    assert merged[0]["reasoning_tokens"] is None
    assert merged[0]["reconciliation"]["status"] == "incomplete_metadata"

    summary = summarize_normalized_runs(merged)
    assert summary["total_user_queries"] == 1
    assert summary["total_embedding_api_calls"] == 1
    assert summary["total_generator_api_calls"] == 1
    assert summary["embedding_tokens"] == 10
    assert summary["total_generator_tokens"] == 557
    assert summary["total_rag_tokens"] == 567
    assert summary["avg_total_rag_tokens_per_query"] == 567.0
    assert summary["reasoning_tokens"] is None
    assert summary["reasoning_missing_count"] == 1
    assert summary["reconciliation"]["status"] == "incomplete_metadata"


def test_incomplete_generator_attempt_makes_combined_total_unavailable() -> None:
    record = {
        "request_id": "partial-req",
        "embedding_calls": 1,
        "embedding_tokens": 10,
        "llm_calls": 2,
        "prompt_tokens": 100,
        "output_tokens": 20,
        "reasoning_tokens": None,
        "total_tokens": None,
        "error": True,
        "api_usage_records": [
            {
                "request_id": "partial-req",
                "api_call_type": "generator",
                "attempt_number": 1,
                "normalized_tokens": {
                    "prompt_tokens": 100, "output_tokens": 20,
                    "reasoning_tokens": None, "total_tokens": 120,
                },
            },
            {
                "request_id": "partial-req",
                "api_call_type": "generator",
                "attempt_number": 2,
                "request_status": "error",
                "normalized_tokens": {
                    "prompt_tokens": None, "output_tokens": None,
                    "reasoning_tokens": None, "total_tokens": None,
                },
            },
        ],
    }
    summary = summarize_normalized_runs([record])
    assert summary["generator_metadata_complete"] is False
    assert summary["total_rag_tokens"] is None
    assert summary["avg_total_rag_tokens_per_query"] is None
    assert summary["avg_generator_tokens_per_query"] is None



def test_free_tier_zero_cost_is_complete_without_reasoning_metadata() -> None:
    result = calculate_api_call_cost(
        model_name="gemini-2.5-flash",
        api_call_type="generator",
        prompt_tokens=519,
        visible_output_tokens=109,
        reasoning_tokens=None,
        pricing_tier="free",
    )
    # Missing thoughtsTokenCount cannot change the actual free-tier provider charge.
    assert result["cost_status"] == "complete"
    assert result["total_cost_usd"] == 0.0
    # Keep the paid-tier counterfactual visible, but do not call it verified billing.
    assert result["paid_tier_estimated_cost_usd"] is not None


def test_paid_tier_cost_stays_partial_when_reasoning_metadata_is_missing() -> None:
    result = calculate_api_call_cost(
        model_name="gemini-2.5-flash",
        api_call_type="generator",
        prompt_tokens=519,
        visible_output_tokens=109,
        reasoning_tokens=None,
        pricing_tier="standard",
    )
    assert result["cost_status"] == "partial_missing_reasoning"
    assert result["total_cost_usd"] is not None


def test_budget_outlook_classification_states() -> None:
    common = dict(
        daily_limit_usd=10.0, monthly_limit_usd=None, today_requests=1,
        today_cost_complete=True, daily_utilization=0.25,
        month_to_date_cost_complete=True, month_to_date_utilization=None,
        monthly_utilization=None,
    )
    assert classify_budget_outlook(**common) == "within_limit"
    assert classify_budget_outlook(**{**common, "daily_utilization": 0.80}) == "near_limit"
    assert classify_budget_outlook(**{**common, "daily_utilization": 1.0}) == "over_budget"
    assert classify_budget_outlook(**{**common, "today_cost_complete": False}) == "insufficient_data"
    assert classify_budget_outlook(**{**common, "daily_limit_usd": None, "monthly_limit_usd": None}) == "not_configured"


def test_budget_outlook_accepts_complete_free_tier_zero_cost() -> None:
    assert classify_budget_outlook(
        daily_limit_usd=5.0, monthly_limit_usd=None, today_requests=4,
        today_cost_complete=True, daily_utilization=0.0,
        month_to_date_cost_complete=True, month_to_date_utilization=None,
        monthly_utilization=None,
    ) == "within_limit"


def test_budget_outlook_monthly_incomplete_data_is_not_within_limit() -> None:
    assert classify_budget_outlook(
        daily_limit_usd=None, monthly_limit_usd=100.0, today_requests=0,
        today_cost_complete=True, daily_utilization=None,
        month_to_date_cost_complete=False, month_to_date_utilization=None,
        monthly_utilization=None,
    ) == "insufficient_data"


def test_incomplete_embedding_and_cost_totals_are_not_reported_as_complete() -> None:
    records = [
        {
            "request_id": "embedding-known",
            "embedding_calls": 1,
            "embedding_tokens": 12,
            "llm_calls": 1,
            "prompt_tokens": 100,
            "output_tokens": 20,
            "reasoning_tokens": 5,
            "total_tokens": 125,
            "model_used": "gemini-2.5-flash",
            "embed_model": "gemini-embedding-001",
            "error": False,
        },
        {
            "request_id": "embedding-missing",
            "embedding_calls": 1,
            "embedding_tokens": None,
            "llm_calls": 1,
            "prompt_tokens": 80,
            "output_tokens": 15,
            "reasoning_tokens": 5,
            "total_tokens": 100,
            "model_used": "gemini-2.5-flash",
            "embed_model": "gemini-embedding-001",
            "error": False,
        },
    ]

    summary = summarize_normalized_runs(records, pricing_tier="free")

    assert summary["embedding_metadata_complete"] is False
    assert summary["embedding_missing_count"] == 1
    assert summary["embedding_tokens"] is None
    assert summary["total_rag_tokens"] is None
    assert summary["estimated_cost_usd"] is None
    assert summary["paid_tier_estimated_cost_usd"] is None
    assert summary["cost_status"] == "incomplete_metadata"


def test_cost_per_query_and_successful_query_metrics() -> None:
    records = [
        {
            "request_id": "success-1",
            "llm_calls": 1,
            "embedding_calls": 0,
            "prompt_tokens": 100,
            "output_tokens": 20,
            "reasoning_tokens": 0,
            "total_tokens": 120,
            "error": False,
        },
        {
            "request_id": "failed-1",
            "llm_calls": 1,
            "embedding_calls": 0,
            "prompt_tokens": 50,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 50,
            "error": True,
        },
    ]
    summary = summarize_normalized_runs(
        records,
        pricing_tier="standard",
        input_cost_per_1m=1.0,
        output_cost_per_1m=2.0,
        embed_cost_per_1m=1.0,
    )
    assert summary["cost_status"] == "complete"
    assert summary["cost_per_query_usd"] == round(summary["estimated_cost_usd"] / 2, 8)
    assert summary["cost_per_successful_query_usd"] == round(summary["estimated_cost_usd"], 8)
    assert summary["cost_per_1k_queries_usd"] == round(summary["cost_per_query_usd"] * 1000, 4)


def test_performance_metrics_aggregate_stage_streaming_and_daily_data() -> None:
    records = [
        {
            "run_id": "perf-1", "request_id": "perf-1",
            "timestamp": "2026-12-03T10:00:00+00:00", "latency_ms": 1000.0,
            "prompt_tokens": 100, "output_tokens": 20, "reasoning_tokens": 0,
            "total_tokens": 120, "embedding_calls": 1, "embedding_tokens": 5,
            "llm_calls": 1, "llm_retries": 1, "retry_count": 1,
            "error": False, "cache_status": "miss", "flags": [], "tags": [],
            "stage_timings_ms": {"retrieval_pipeline": 100.0, "llm_generation": 500.0},
            "embedding_latency_ms": 30.0, "vector_search_latency_ms": 40.0,
            "generation_duration_ms": 450.0, "model_ttft_ms": 120.0,
            "inter_chunk_avg_ms": 15.0, "inter_chunk_p95_ms": 25.0,
            "streaming_metadata_available": True,
        },
        {
            "run_id": "perf-2", "request_id": "perf-2",
            "timestamp": "2026-12-03T11:00:00+00:00", "latency_ms": 2000.0,
            "prompt_tokens": 80, "output_tokens": 10, "reasoning_tokens": 0,
            "total_tokens": 90, "embedding_calls": 0, "embedding_tokens": 0,
            "llm_calls": 1, "llm_retries": 0, "retry_count": 0,
            "error": True, "error_type": "ReadTimeout", "cache_status": "exact",
            "flags": [], "tags": [], "stage_timings_ms": {"llm_generation": 700.0},
            "embedding_latency_ms": None, "vector_search_latency_ms": None,
            "generation_duration_ms": None, "model_ttft_ms": None,
            "inter_chunk_avg_ms": None, "inter_chunk_p95_ms": None,
            "streaming_metadata_available": False,
        },
    ]
    summary = summarize_normalized_runs(records, hours=24)
    assert summary["latency_p99_ms"] == 1990.0
    assert summary["success_rate"] == 0.5
    assert summary["retry_rate"] == 0.5
    assert summary["timeout_count"] == 1
    assert summary["avg_model_ttft_ms"] == 120.0
    assert summary["avg_inter_chunk_latency_ms"] == 15.0
    assert summary["streaming_samples"] == 1
    assert summary["stage_latency_summary"]["llm_generation"] == {"avg_ms": 600.0, "samples": 2}
    assert summary["avg_embedding_latency_ms"] == 30.0
    assert summary["avg_vector_search_latency_ms"] == 40.0
    assert summary["exact_cache_hits"] == 1



def test_extract_run_fields_reads_smithdb_metadata_and_feedback_stats() -> None:
    run = SimpleNamespace(
        id="smithdb-run-1",
        metadata={
            "request_id": "request-1",
            "flags": ["prompt_injection", "pii_redacted"],
            "blocked_reason": "prompt_injection",
            "token_usage": {"total_tokens": 12},
        },
        extra={},
        outputs={},
        tags=[],
        feedback_stats={
            "online_faithfulness": {"avg": 0.91},
            "online_answer_relevancy": {"avg": 0.88},
            "online_citation_quality": {"avg": 0.95},
            "online_policy_correctness": {"avg": 0.90},
            "online_safe_refusal": {"avg": 1.0},
            "user_thumbs": {"avg": 1.0},
        },
        start_time=None,
        end_time=None,
        error=None,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
    )
    normalized = _extract_run_fields(run)
    assert normalized["request_id"] == "request-1"
    assert normalized["flags"] == ["prompt_injection", "pii_redacted"]
    assert normalized["blocked_reason"] == "prompt_injection"
    assert normalized["faithfulness_score"] == 0.91
    assert normalized["relevancy_score"] == 0.88
    assert normalized["citation_quality_score"] == 0.95
    assert normalized["policy_correctness_score"] == 0.90
    assert normalized["safe_refusal_score"] == 1.0
    assert normalized["thumbs_score"] == 1.0
