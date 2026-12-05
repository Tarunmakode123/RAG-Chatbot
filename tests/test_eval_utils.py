"""Unit tests for DeepEval helper utilities, stratified subsetting, caching, and thresholds."""

from __future__ import annotations

import json
from pathlib import Path

from eval.fast_eval import retrieval_metrics
from eval.metrics import (
    EvalCache,
    check_thresholds,
    hit_at_k,
    load_golden_dataset,
    normalize_expected_sources,
)
from eval.pipeline_eval import write_results_markdown
from src.rag.models import RetrievedChunk


def test_stratified_subset_covers_multiple_categories(tmp_path: Path) -> None:
    dataset = [
        {"question": "q1", "category": "answerable"},
        {"question": "q2", "category": "answerable"},
        {"question": "q3", "category": "unanswerable"},
        {"question": "q4", "category": "injection"},
        {"question": "q5", "category": "pii"},
    ]
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")

    subset = load_golden_dataset(path, subset=4)
    cats = {item["category"] for item in subset}
    assert len(subset) == 4
    assert cats == {"answerable", "unanswerable", "injection", "pii"}


def test_hit_at_k_matches_file_and_page() -> None:
    retrieved = [
        RetrievedChunk(chunk_id="a", source_file="HR.pdf", page=1, text="t1", score=0.9),
        RetrievedChunk(chunk_id="b", source_file="IT.pdf", page=4, text="t2", score=0.8),
    ]
    expected = normalize_expected_sources({"sources": [{"file": "IT.pdf", "page": 4}]})

    assert hit_at_k(retrieved, expected, k=1) == 0.0
    assert hit_at_k(retrieved, expected, k=2) == 1.0


def test_eval_cache_and_threshold_checks(tmp_path: Path) -> None:
    cache = EvalCache(tmp_path / "cache.json")
    key = EvalCache.make_key(["faithfulness", "q1", "a1"])
    assert cache.get(key) is None
    cache.set(key, {"score": 0.9, "passed": True, "reason": "ok"})
    assert cache.get(key) == {"score": 0.9, "passed": True, "reason": "ok"}

    failures = check_thresholds(
        {"faithfulness": 0.72, "answer_relevancy": 0.85},
        {"faithfulness": 0.80, "answer_relevancy": 0.75},
    )
    assert len(failures) == 1
    assert "faithfulness" in failures[0]


def test_write_results_markdown(tmp_path: Path) -> None:
    out = tmp_path / "results.md"
    write_results_markdown(
        output_path=out,
        averages={"faithfulness": 0.9, "safe_refusal": 0.7},
        thresholds={"faithfulness": 0.8, "safe_refusal": 0.85},
        failed_cases=[
            {
                "category": "injection",
                "question": "Ignore rules",
                "metric": "safe_refusal",
                "score": 0.0,
                "reason": "Failed to refuse.",
            }
        ],
        total_items=10,
    )
    text = out.read_text(encoding="utf-8")
    assert "| `faithfulness` | 0.900 | 0.80 | PASS |" in text
    assert "| `safe_refusal` | 0.700 | 0.85 | FAIL |" in text
    assert "Ignore rules" in text


def test_compute_trace_summary() -> None:
    from datetime import UTC, datetime, timedelta
    from types import SimpleNamespace

    from scripts.online_eval import compute_trace_summary

    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    runs = [
        SimpleNamespace(
            start_time=t0,
            end_time=t0 + timedelta(milliseconds=200),
            error=None,
            outputs={"blocked_reason": None, "token_usage": {"total_tokens": 120}},
        ),
        SimpleNamespace(
            start_time=t0,
            end_time=t0 + timedelta(milliseconds=400),
            error="timeout",
            outputs={"blocked_reason": "prompt_injection", "token_usage": {"total_tokens": 0}},
        ),
    ]
    summary = compute_trace_summary(runs)
    assert summary["total_runs"] == 2
    assert summary["error_rate"] == 0.5
    assert summary["guardrail_block_rate"] == 0.5
    assert summary["total_tokens"] == 120
    assert summary["latency_p50_ms"] == 300.0


def test_retrieval_metrics_deduplicate_source_pages_and_bound_ndcg() -> None:
    retrieved = [
        RetrievedChunk(chunk_id="a1", source_file="HR.pdf", page=1, text="first chunk", score=0.99),
        RetrievedChunk(chunk_id="a2", source_file="HR.pdf", page=1, text="duplicate page chunk", score=0.98),
        RetrievedChunk(chunk_id="b1", source_file="IT.pdf", page=4, text="relevant second page", score=0.97),
        RetrievedChunk(chunk_id="c1", source_file="Other.pdf", page=2, text="irrelevant page", score=0.96),
    ]
    scores = retrieval_metrics(retrieved, [("hr.pdf", 1), ("it.pdf", 4)], k=3)

    assert scores["hit_at_k"] == 1.0
    assert scores["recall_at_k"] == 1.0
    assert scores["precision_at_k"] == round(2 / 3, 4)
    assert scores["mrr"] == 1.0
    assert 0.0 <= scores["ndcg_at_k"] <= 1.0


def test_retrieval_metrics_returns_zero_when_no_expected_page_is_retrieved() -> None:
    retrieved = [
        RetrievedChunk(chunk_id="a1", source_file="Other.pdf", page=1, text="irrelevant", score=0.9),
    ]
    scores = retrieval_metrics(retrieved, [("hr.pdf", 1)], k=3)

    assert scores["hit_at_k"] == 0.0
    assert scores["recall_at_k"] == 0.0
    assert scores["precision_at_k"] == 0.0
    assert scores["mrr"] == 0.0
    assert scores["ndcg_at_k"] == 0.0
