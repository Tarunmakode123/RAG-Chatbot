"""Live LangSmith telemetry aggregation and Before/After benchmark loader."""

from __future__ import annotations

import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.rag.config import Settings, get_settings
from src.rag.logging_utils import get_langsmith_client

BENCHMARK_DIR = Path("data/benchmarks")
_METRICS_CACHE: dict[tuple[str, int], tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SECONDS = 10.0


def _percentile(values: list[float], pct: float) -> float:
    """Pure-Python linear-interpolated percentile (keeps runtime free of numpy)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def estimate_cost_usd(
    prompt_tokens: int,
    output_tokens: int,
    *,
    reasoning_tokens: int = 0,
    embedding_tokens: int = 0,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
) -> float:
    """Estimate USD cost from embedding input, LLM prompt, visible output, and reasoning tokens."""
    cost = ((prompt_tokens + embedding_tokens) / 1_000_000.0) * input_cost_per_1m + (
        (output_tokens + reasoning_tokens) / 1_000_000.0
    ) * output_cost_per_1m
    return round(cost, 6)


def _extract_run_fields(run: Any) -> dict[str, Any]:
    """Normalize a LangSmith Run object into anonymized metric fields (zero PII)."""
    extra = getattr(run, "extra", None) or {}
    metadata = extra.get("metadata") or {}
    outputs = getattr(run, "outputs", None) or {}

    usage = metadata.get("token_usage") or outputs.get("token_usage") or {}
    if not isinstance(usage, dict) and isinstance(outputs.get("metadata"), dict):
        usage = outputs["metadata"].get("token_usage") or {}
    if not isinstance(usage, dict):
        usage = {}

    prompt_tokens = int(
        usage.get("prompt_tokens") or getattr(run, "prompt_tokens", 0) or 0
    )
    output_tokens = int(
        usage.get("output_tokens") or getattr(run, "completion_tokens", 0) or 0
    )
    total_tokens = int(
        usage.get("total_tokens")
        or getattr(run, "total_tokens", 0)
        or (prompt_tokens + output_tokens)
    )
    explicit_reasoning = int(
        usage.get("reasoning_tokens") or usage.get("thinking_tokens") or 0
    )
    reasoning_tokens = (
        explicit_reasoning
        if explicit_reasoning > 0
        else max(0, total_tokens - (prompt_tokens + output_tokens))
    )
    gemini_output_tokens = output_tokens + reasoning_tokens

    latency_ms = 0.0
    start_time = getattr(run, "start_time", None)
    end_time = getattr(run, "end_time", None)
    if start_time and end_time:
        latency_ms = round((end_time - start_time).total_seconds() * 1000.0, 2)
    elif outputs.get("latency_ms"):
        latency_ms = float(outputs.get("latency_ms") or 0.0)

    flags = list(metadata.get("flags") or outputs.get("flags") or [])
    blocked_reason = metadata.get("blocked_reason")
    if blocked_reason is None and isinstance(outputs.get("metadata"), dict):
        blocked_reason = outputs["metadata"].get("blocked_reason")

    cache_status = str(metadata.get("cache_status") or "miss")
    if "embedding_calls" in usage or "embedding_calls" in metadata:
        embedding_calls = int(usage.get("embedding_calls") or metadata.get("embedding_calls") or 0)
    else:
        embedding_calls = 1 if (total_tokens > 0 or cache_status == "semantic") else 0

    raw_emb_tok = int(usage.get("embedding_tokens") or metadata.get("embedding_tokens") or 0)
    embedding_tokens_estimated = False
    if raw_emb_tok > 0:
        embedding_tokens = raw_emb_tok
    elif embedding_calls > 0:
        inputs = getattr(run, "inputs", None) or {}
        if isinstance(inputs, dict) and isinstance(inputs.get("payload"), dict):
            inputs = inputs["payload"]
        question_txt = str(inputs.get("question") or "").strip() if isinstance(inputs, dict) else ""
        chars = int(
            usage.get("embedding_chars")
            or metadata.get("embedding_chars")
            or len(question_txt)
        )
        embedding_tokens = max(1, math.ceil(chars / 4)) if chars > 0 else 0
        embedding_tokens_estimated = embedding_tokens > 0
    else:
        embedding_tokens = 0

    if "llm_calls" in usage or "llm_calls" in metadata:
        llm_calls = int(usage.get("llm_calls") or metadata.get("llm_calls") or 0)
    else:
        llm_calls = 1 if total_tokens > 0 else 0

    combined_input_tokens = embedding_tokens + prompt_tokens
    combined_total_tokens = embedding_tokens + total_tokens
    tags = list(getattr(run, "tags", None) or [])
    feedback_stats = getattr(run, "feedback_stats", None) or {}

    thumbs_score: float | None = None
    if isinstance(feedback_stats.get("user_thumbs"), dict):
        avg_val = feedback_stats["user_thumbs"].get("avg")
        if avg_val is not None:
            thumbs_score = float(avg_val)

    faithfulness_score: float | None = None
    if isinstance(feedback_stats.get("online_faithfulness"), dict):
        avg_val = feedback_stats["online_faithfulness"].get("avg")
        if avg_val is not None:
            faithfulness_score = float(avg_val)

    relevancy_score: float | None = None
    if isinstance(feedback_stats.get("online_answer_relevancy"), dict):
        avg_val = feedback_stats["online_answer_relevancy"].get("avg")
        if avg_val is not None:
            relevancy_score = float(avg_val)

    llm_retries = int(usage.get("llm_retries") or metadata.get("llm_retries") or 0)
    retrieval_stats = metadata.get("retrieval_stats") or {}
    if not isinstance(retrieval_stats, dict):
        retrieval_stats = {}
    sources_out = outputs.get("sources") or []
    scores_from_sources = [
        float(s.get("score"))
        for s in sources_out
        if isinstance(s, dict) and s.get("score") is not None
    ]
    kept_chunks = int(
        retrieval_stats["kept_chunks"]
        if "kept_chunks" in retrieval_stats
        else (metadata.get("source_count") or len(sources_out) or 0)
    )
    raw_chunks = int(
        retrieval_stats["raw_chunks"]
        if "raw_chunks" in retrieval_stats
        else kept_chunks
    )
    best_score = retrieval_stats.get("best_score")
    if best_score is None and scores_from_sources:
        best_score = round(max(scores_from_sources), 4)
    avg_chunk_score = retrieval_stats.get("avg_score")
    if avg_chunk_score is None and scores_from_sources:
        avg_chunk_score = round(sum(scores_from_sources) / len(scores_from_sources), 4)
    context_pruned = "context_pruned" in flags
    not_found_hit = (
        blocked_reason == "not_found"
        or "not_found_in_context" in flags
        or "low_retrieval_score" in flags
    )

    return {
        "run_id": str(getattr(run, "id", "")),
        "run_url": str(getattr(run, "url", "") or ""),
        "timestamp": start_time.isoformat() if start_time else "",
        "latency_ms": latency_ms,
        "embedding_tokens": embedding_tokens,
        "embedding_tokens_estimated": embedding_tokens_estimated,
        "prompt_tokens": prompt_tokens,
        "combined_input_tokens": combined_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "gemini_output_tokens": gemini_output_tokens,
        "total_tokens": total_tokens,
        "combined_total_tokens": combined_total_tokens,
        "embedding_calls": embedding_calls,
        "llm_calls": llm_calls,
        "total_api_calls": embedding_calls + llm_calls,
        "llm_retries": llm_retries,
        "kept_chunks": kept_chunks,
        "raw_chunks": raw_chunks,
        "best_score": float(best_score) if best_score is not None else None,
        "avg_chunk_score": float(avg_chunk_score) if avg_chunk_score is not None else None,
        "context_pruned": context_pruned,
        "not_found_hit": not_found_hit,
        "error": bool(getattr(run, "error", None)),
        "blocked": blocked_reason is not None and blocked_reason not in {"greeting", "courtesy"},
        "blocked_reason": blocked_reason,
        "quota_blocked": "quota_exceeded" in flags or blocked_reason == "quota_exceeded",
        "cache_status": cache_status,
        "model_used": str(metadata.get("model_used") or ""),
        "user_hash": str(metadata.get("user_hash") or "anonymous"),
        "flags": flags,
        "tags": tags,
        "thumbs_score": thumbs_score,
        "faithfulness_score": faithfulness_score,
        "relevancy_score": relevancy_score,
    }


def summarize_normalized_runs(
    records: list[dict[str, Any]],
    *,
    hours: int = 168,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
) -> dict[str, Any]:
    """Aggregate normalized run records into 5-pillar KPI summary metrics."""
    count = len(records)
    latencies = [r["latency_ms"] for r in records if r["latency_ms"] > 0]
    total_embedding_tokens = sum(r.get("embedding_tokens", 0) for r in records)
    any_emb_estimated = any(r.get("embedding_tokens_estimated", False) for r in records)
    total_prompt = sum(r["prompt_tokens"] for r in records)
    total_combined_input = total_embedding_tokens + total_prompt
    total_output = sum(r["output_tokens"] for r in records)
    total_tokens = sum(r["total_tokens"] for r in records)
    total_combined_tokens = total_embedding_tokens + total_tokens
    total_reasoning = sum(
        r.get(
            "reasoning_tokens",
            max(0, r["total_tokens"] - (r["prompt_tokens"] + r["output_tokens"])),
        )
        for r in records
    )
    total_gemini_output = total_output + total_reasoning
    total_embedding_calls = sum(
        r.get("embedding_calls", 1 if r["total_tokens"] > 0 else 0) for r in records
    )
    total_llm_calls = sum(
        r.get("llm_calls", 1 if r["total_tokens"] > 0 else 0) for r in records
    )
    total_api_calls = total_embedding_calls + total_llm_calls
    llm_retries = sum(r.get("llm_retries", 0) for r in records)
    errors = sum(1 for r in records if r["error"])
    blocked = sum(1 for r in records if r["blocked"])
    quota_blocked = sum(1 for r in records if r["quota_blocked"])
    cache_hits = sum(1 for r in records if r["cache_status"] in {"exact", "semantic"})

    best_scores = [float(r["best_score"]) for r in records if r.get("best_score") is not None]
    avg_scores = [float(r["avg_chunk_score"]) for r in records if r.get("avg_chunk_score") is not None]
    retrieval_records = [
        r
        for r in records
        if r.get("kept_chunks", 0) > 0 or r.get("raw_chunks", 0) > 0 or r.get("not_found_hit")
    ]
    pruned_count = sum(1 for r in records if r.get("context_pruned"))
    not_found_count = sum(1 for r in records if r.get("not_found_hit"))

    thumbs_vals = [r["thumbs_score"] for r in records if r["thumbs_score"] is not None]
    faith_vals = [r["faithfulness_score"] for r in records if r["faithfulness_score"] is not None]
    rel_vals = [r["relevancy_score"] for r in records if r["relevancy_score"] is not None]

    est_cost = estimate_cost_usd(
        total_prompt,
        total_output,
        reasoning_tokens=total_reasoning,
        embedding_tokens=total_embedding_tokens,
        input_cost_per_1m=input_cost_per_1m,
        output_cost_per_1m=output_cost_per_1m,
    )
    avg_tokens = round(total_tokens / count, 1) if count else 0.0
    llm_run_count = sum(1 for r in records if r["total_tokens"] > 0)
    avg_tokens_per_llm_run = (
        round(total_combined_tokens / llm_run_count, 1) if llm_run_count else 0.0
    )
    cost_per_1k = round((est_cost / count) * 1000.0, 4) if count else 0.0
    throughput_per_hour = round(count / max(1, hours), 2)

    return {
        "total_runs": count,
        "llm_runs": llm_run_count,
        "throughput_per_hour": throughput_per_hour,
        "latency_min_ms": round(min(latencies), 2) if latencies else 0.0,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "latency_max_ms": round(max(latencies), 2) if latencies else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "embedding_tokens": total_embedding_tokens,
        "embedding_tokens_estimated": any_emb_estimated,
        "prompt_tokens": total_prompt,
        "combined_input_tokens": total_combined_input,
        "output_tokens": total_output,
        "reasoning_tokens": total_reasoning,
        "gemini_output_tokens": total_gemini_output,
        "total_tokens": total_tokens,
        "combined_total_tokens": total_combined_tokens,
        "embedding_calls": total_embedding_calls,
        "llm_calls": total_llm_calls,
        "total_api_calls": total_api_calls,
        "llm_retries": llm_retries,
        "avg_tokens_per_query": avg_tokens,
        "avg_tokens_per_llm_run": avg_tokens_per_llm_run,
        "estimated_cost_usd": est_cost,
        "cost_per_1k_queries_usd": cost_per_1k,
        "error_count": errors,
        "error_rate": round(errors / count, 4) if count else 0.0,
        "guardrail_block_count": blocked,
        "guardrail_block_rate": round(blocked / count, 4) if count else 0.0,
        "quota_blocked_count": quota_blocked,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / count, 4) if count else 0.0,
        "avg_best_score": round(sum(best_scores) / len(best_scores), 4) if best_scores else None,
        "avg_similarity_score": round(sum(avg_scores) / len(avg_scores), 4) if avg_scores else None,
        "avg_raw_chunks": (
            round(sum(r.get("raw_chunks", 0) for r in retrieval_records) / len(retrieval_records), 2)
            if retrieval_records
            else 0.0
        ),
        "avg_kept_chunks": (
            round(sum(r.get("kept_chunks", 0) for r in retrieval_records) / len(retrieval_records), 2)
            if retrieval_records
            else 0.0
        ),
        "pruned_count": pruned_count,
        "pruned_rate": round(pruned_count / len(retrieval_records), 4) if retrieval_records else 0.0,
        "not_found_count": not_found_count,
        "not_found_rate": round(not_found_count / count, 4) if count else 0.0,
        "thumbs_count": len(thumbs_vals),
        "thumbs_up_rate": round(sum(thumbs_vals) / len(thumbs_vals), 4) if thumbs_vals else None,
        "avg_faithfulness": round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        "avg_answer_relevancy": round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None,
    }


def load_saved_benchmarks(benchmark_dir: Path = BENCHMARK_DIR) -> dict[str, Any]:
    """Load saved v1_baseline.json and v2_advanced.json offline benchmark snapshots if present."""
    result: dict[str, Any] = {"baseline": None, "advanced": None}
    for key, filename in (("baseline", "v1_baseline.json"), ("advanced", "v2_advanced.json")):
        path = benchmark_dir / filename
        if path.exists():
            try:
                result[key] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                result[key] = None
    return result


def fetch_analytics_snapshot(
    *,
    settings: Settings | None = None,
    hours: int = 168,
    limit: int = 100,
    bypass_cache: bool = False,
) -> dict[str, Any]:
    """Fetch live telemetry from LangSmith + saved offline benchmark snapshots."""
    cfg = settings or get_settings()
    cache_key = (cfg.langsmith_project, hours)
    now = time.monotonic()

    if not bypass_cache and cache_key in _METRICS_CACHE:
        cached_at, cached_payload = _METRICS_CACHE[cache_key]
        if now - cached_at < _CACHE_TTL_SECONDS:
            return cached_payload

    client = get_langsmith_client(cfg)
    langsmith_connected = client is not None and bool(cfg.langsmith_api_key)
    langsmith_project_url = ""
    records: list[dict[str, Any]] = []
    langsmith_error: str | None = None

    if client is not None:
        try:
            try:
                proj = client.read_project(project_name=cfg.langsmith_project)
                langsmith_project_url = str(getattr(proj, "url", "") or "")
            except Exception:  # noqa: BLE001
                langsmith_project_url = ""

            start_time = datetime.now(UTC) - timedelta(hours=hours)
            runs = list(
                client.list_runs(
                    project_name=cfg.langsmith_project,
                    is_root=True,
                    start_time=start_time,
                    limit=limit,
                )
            )
            records = [_extract_run_fields(r) for r in runs]
        except Exception as exc:  # noqa: BLE001 - return graceful empty telemetry on API fault
            langsmith_error = type(exc).__name__

    overall = summarize_normalized_runs(
        records,
        hours=hours,
        input_cost_per_1m=cfg.gemini_input_cost_per_1m,
        output_cost_per_1m=cfg.gemini_output_cost_per_1m,
    )

    lat_buckets = {"under_500ms": 0, "ms_500_2000": 0, "ms_2000_5000": 0, "over_5000ms": 0}
    tok_buckets = {"zero_tok": 0, "tok_1_600": 0, "tok_601_1000": 0, "over_1000_tok": 0}
    user_buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        ms = rec["latency_ms"]
        if ms < 500:
            lat_buckets["under_500ms"] += 1
        elif ms < 2000:
            lat_buckets["ms_500_2000"] += 1
        elif ms <= 5000:
            lat_buckets["ms_2000_5000"] += 1
        else:
            lat_buckets["over_5000ms"] += 1

        tok = rec["total_tokens"]
        if tok == 0:
            tok_buckets["zero_tok"] += 1
        elif tok <= 600:
            tok_buckets["tok_1_600"] += 1
        elif tok <= 1000:
            tok_buckets["tok_601_1000"] += 1
        else:
            tok_buckets["over_1000_tok"] += 1

        user_buckets.setdefault(rec["user_hash"], []).append(rec)

    user_breakdown = [
        {
            "user_hash": u_hash,
            **summarize_normalized_runs(
                u_recs,
                input_cost_per_1m=cfg.gemini_input_cost_per_1m,
                output_cost_per_1m=cfg.gemini_output_cost_per_1m,
            ),
        }
        for u_hash, u_recs in sorted(
            user_buckets.items(), key=lambda kv: len(kv[1]), reverse=True
        )
    ]

    experiments: dict[str, dict[str, Any]] = {}
    exp_buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        for tag in rec["tags"]:
            if tag.startswith("experiment:"):
                exp_name = tag.split(":", 1)[1]
                exp_buckets.setdefault(exp_name, []).append(rec)
    for exp_name, exp_records in exp_buckets.items():
        experiments[exp_name] = summarize_normalized_runs(
            exp_records,
            input_cost_per_1m=cfg.gemini_input_cost_per_1m,
            output_cost_per_1m=cfg.gemini_output_cost_per_1m,
        )

    recent_runs = [
        {
            "run_id": r["run_id"],
            "run_url": r["run_url"],
            "user_hash": r["user_hash"],
            "timestamp": r["timestamp"],
            "latency_ms": r["latency_ms"],
            "embedding_tokens": r["embedding_tokens"],
            "prompt_tokens": r["prompt_tokens"],
            "combined_input_tokens": r["combined_input_tokens"],
            "output_tokens": r["output_tokens"],
            "reasoning_tokens": r["reasoning_tokens"],
            "gemini_output_tokens": r["gemini_output_tokens"],
            "total_tokens": r["total_tokens"],
            "combined_total_tokens": r["combined_total_tokens"],
            "embedding_calls": r["embedding_calls"],
            "llm_calls": r["llm_calls"],
            "cache_status": r["cache_status"],
            "model_used": r["model_used"],
            "flags": r["flags"],
            "tags": r["tags"],
            "error": r["error"],
            "thumbs_score": r["thumbs_score"],
        }
        for r in records[:25]
    ]

    model_buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec["llm_calls"] > 0 or rec["total_tokens"] > 0:
            m_name = rec["model_used"] or cfg.gemini_model
            model_buckets.setdefault(m_name, []).append(rec)

    model_breakdown: list[dict[str, Any]] = [
        {
            "model": cfg.gemini_embed_model,
            "role": "Retrieval (Embedding)",
            "calls": overall["embedding_calls"],
            "input_tokens": overall["embedding_tokens"],
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": overall["embedding_tokens"],
            "estimated_cost_usd": estimate_cost_usd(
                0,
                0,
                embedding_tokens=overall["embedding_tokens"],
                input_cost_per_1m=cfg.gemini_input_cost_per_1m,
                output_cost_per_1m=cfg.gemini_output_cost_per_1m,
            ),
        }
    ]
    for m_name, m_recs in sorted(model_buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        m_prompt = sum(r["prompt_tokens"] for r in m_recs)
        m_out = sum(r["output_tokens"] for r in m_recs)
        m_reas = sum(r["reasoning_tokens"] for r in m_recs)
        m_tot = sum(r["total_tokens"] for r in m_recs)
        model_breakdown.append(
            {
                "model": m_name,
                "role": "Generator (LLM)",
                "calls": sum(r["llm_calls"] for r in m_recs),
                "input_tokens": m_prompt,
                "output_tokens": m_out,
                "reasoning_tokens": m_reas,
                "total_tokens": m_tot,
                "estimated_cost_usd": estimate_cost_usd(
                    m_prompt,
                    m_out,
                    reasoning_tokens=m_reas,
                    input_cost_per_1m=cfg.gemini_input_cost_per_1m,
                    output_cost_per_1m=cfg.gemini_output_cost_per_1m,
                ),
            }
        )

    payload = {
        "synced_at": datetime.now(UTC).isoformat(),
        "project": cfg.langsmith_project,
        "langsmith_project_url": langsmith_project_url,
        "hours": hours,
        "langsmith_connected": langsmith_connected,
        "langsmith_error": langsmith_error,
        "pricing_per_1m_usd": {
            "input": cfg.gemini_input_cost_per_1m,
            "output": cfg.gemini_output_cost_per_1m,
        },
        "governance": {
            "daily_token_quota": cfg.daily_token_quota,
            "rate_limit_per_minute": cfg.rate_limit_per_minute,
            "top_k": cfg.top_k,
            "max_context_chunks": cfg.max_context_chunks,
            "similarity_threshold": cfg.similarity_threshold,
            "embed_model": cfg.gemini_embed_model,
            "llm_model": cfg.gemini_model,
            "fast_model": cfg.gemini_fast_model,
        },
        "live_summary": overall,
        "latency_distribution": lat_buckets,
        "token_distribution": tok_buckets,
        "model_breakdown": model_breakdown,
        "user_breakdown": user_breakdown,
        "experiments": experiments,
        "recent_runs": recent_runs,
        "benchmarks": load_saved_benchmarks(),
    }
    _METRICS_CACHE[cache_key] = (now, payload)
    return payload
