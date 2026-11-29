"""Unit tests for LangSmith telemetry aggregation and /api/metrics endpoint."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from api.index import create_app
from src.rag.analytics import (
    estimate_cost_usd,
    fetch_analytics_snapshot,
    summarize_normalized_runs,
)
from src.rag.config import Settings


def test_estimate_cost_and_summarize_runs() -> None:
    cost = estimate_cost_usd(1_000_000, 500_000, input_cost_per_1m=0.15, output_cost_per_1m=0.60)
    assert cost == 0.45

    records = [
        {
            "run_id": "r1",
            "timestamp": "2026-01-01T00:00:00Z",
            "latency_ms": 1000.0,
            "prompt_tokens": 800,
            "output_tokens": 100,
            "total_tokens": 900,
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
            "timestamp": "2026-01-01T00:01:00Z",
            "latency_ms": 20.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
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
                    "token_usage": {
                        "embedding_tokens": 11,
                        "prompt_tokens": 544,
                        "output_tokens": 61,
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
    assert payload["langsmith_project_url"] == "https://smith.langchain.com/o/org/projects/p/proj"
    assert payload["live_summary"]["total_runs"] == 1
    assert payload["live_summary"]["llm_runs"] == 1
    assert payload["live_summary"]["avg_tokens_per_llm_run"] == 706.0
    assert payload["live_summary"]["embedding_tokens"] == 11
    assert payload["live_summary"]["prompt_tokens"] == 544
    assert payload["live_summary"]["combined_input_tokens"] == 555
    assert payload["live_summary"]["output_tokens"] == 61
    assert payload["live_summary"]["reasoning_tokens"] == 90
    assert payload["live_summary"]["gemini_output_tokens"] == 151
    assert payload["live_summary"]["total_tokens"] == 695
    assert payload["live_summary"]["combined_total_tokens"] == 706
    assert payload["live_summary"]["embedding_calls"] == 1
    assert payload["live_summary"]["llm_calls"] == 1
    assert payload["live_summary"]["total_api_calls"] == 2
    assert payload["live_summary"]["llm_retries"] == 1
    assert payload["live_summary"]["avg_best_score"] == 0.78
    assert payload["live_summary"]["avg_raw_chunks"] == 6.0
    assert payload["live_summary"]["avg_kept_chunks"] == 3.0
    assert payload["live_summary"]["pruned_count"] == 1
    assert payload["live_summary"]["pruned_rate"] == 1.0
    assert len(payload["model_breakdown"]) == 2
    assert payload["model_breakdown"][0]["role"] == "Retrieval (Embedding)"
    assert payload["model_breakdown"][1]["model"] == "gemini-2.5-flash"
    assert payload["governance"]["daily_token_quota"] == settings.daily_token_quota
    assert payload["latency_distribution"]["ms_500_2000"] == 1
    assert payload["token_distribution"]["tok_601_1000"] == 1
    assert payload["user_breakdown"][0]["user_hash"] == "user-hash-01"
    assert payload["user_breakdown"][0]["reasoning_tokens"] == 90
    assert payload["user_breakdown"][0]["gemini_output_tokens"] == 151
    assert "v1-baseline" in payload["experiments"]

    app = create_app(settings)
    metrics_fn = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/metrics")
    api_res = metrics_fn(hours=24, refresh=True)
    assert api_res["live_summary"]["total_runs"] == 1
    assert api_res["live_summary"]["reasoning_tokens"] == 90


def test_extract_token_usage_separates_reasoning_tokens() -> None:
    from src.rag.llm import _extract_token_usage

    with_thoughts = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=544,
            candidates_token_count=61,
            thoughts_token_count=90,
            total_token_count=695,
        )
    )
    parsed = _extract_token_usage(with_thoughts)
    assert parsed == {
        "prompt_tokens": 544,
        "output_tokens": 61,
        "reasoning_tokens": 90,
        "total_tokens": 695,
        "llm_calls": 1,
    }


def test_embed_query_with_usage_tracks_count_tokens() -> None:
    from src.rag.retriever import embed_query_with_usage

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
    assert usage["embedding_chars"] == 40
