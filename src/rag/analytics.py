"""Live LangSmith & Gemini telemetry aggregation, deduplication, reconciliation, and pricing."""

from __future__ import annotations

import calendar
import json
import math
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from src.rag.config import Settings, get_settings
from src.rag.logging_utils import get_langsmith_client
from src.rag.pricing import (
    MODEL_PRICING_CATALOG,
    calculate_api_call_cost,
    get_model_pricing,
    get_pricing_catalog,
    normalize_pricing_tier,
)
from src.rag.usage_store import fetch_persisted_api_usage_records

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


def _opt_int(val: Any) -> int | None:
    """Preserve None when absent; coerce only explicit integers/numeric strings."""
    if val is None or isinstance(val, bool):
        return None
    return int(val)


def estimate_cost_usd(
    prompt_tokens: int,
    output_tokens: int,
    *,
    reasoning_tokens: int = 0,
    embedding_tokens: int = 0,
    cached_content_tokens: int = 0,
    input_cost_per_1m: float = 0.15,
    output_cost_per_1m: float = 0.60,
    cached_input_cost_per_1m: float | None = None,
) -> float:
    """Estimate USD cost from billable input, cached input, embedding, visible output, and reasoning."""
    cached = max(0, cached_content_tokens)
    if cached > 0 and cached_input_cost_per_1m is not None:
        non_cached_prompt = max(0, prompt_tokens - cached)
        prompt_cost = (non_cached_prompt / 1_000_000.0) * input_cost_per_1m + (
            cached / 1_000_000.0
        ) * cached_input_cost_per_1m
    else:
        prompt_cost = (prompt_tokens / 1_000_000.0) * input_cost_per_1m

    emb_cost = (embedding_tokens / 1_000_000.0) * input_cost_per_1m
    out_cost = ((output_tokens + reasoning_tokens) / 1_000_000.0) * output_cost_per_1m
    return round(prompt_cost + emb_cost + out_cost, 6)


def reconcile_generator_tokens(
    *,
    prompt_tokens: int | None,
    visible_output_tokens: int | None,
    reasoning_tokens: int | None,
    api_reported_total: int | None,
    tool_use_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Reconcile Gemini-reported totalTokenCount vs component sum without inventing values."""
    if (
        prompt_tokens is None
        or visible_output_tokens is None
        or reasoning_tokens is None
        or api_reported_total is None
    ):
        return {
            "api_reported_total": api_reported_total,
            "locally_calculated_total": None,
            "difference": None,
            "status": "incomplete_metadata",
        }

    local_total = (
        prompt_tokens
        + visible_output_tokens
        + reasoning_tokens
        + (tool_use_prompt_tokens or 0)
    )
    diff = api_reported_total - local_total
    return {
        "api_reported_total": api_reported_total,
        "locally_calculated_total": local_total,
        "difference": diff,
        "status": "matched" if diff == 0 else "mismatched",
    }


def _merge_modality_maps(target: dict[str, int], source: Any) -> None:
    if not isinstance(source, dict):
        return
    for k, v in source.items():
        if v is not None:
            target[str(k)] = target.get(str(k), 0) + int(v)


def deduplicate_api_usage_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate raw/synchronized API call records by (provider, request_id, api_call_type, attempt)."""
    seen: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for rec in records:
        provider = str(rec.get("provider") or "google").lower()
        req_id = str(rec.get("request_id") or rec.get("run_id") or "")
        call_type = str(rec.get("api_call_type") or "generator")
        attempt = int(rec.get("attempt_number") or 1)
        key = (provider, req_id, call_type, attempt)
        if key not in seen:
            seen[key] = dict(rec)
        else:
            # Prefer record that preserves richer raw_usage_metadata without summing twice.
            existing = seen[key]
            if (existing.get("raw_usage_metadata") is None and rec.get("raw_usage_metadata") is not None) or (
                not existing.get("usage_available") and rec.get("usage_available")
            ):
                seen[key] = dict(rec)
    return list(seen.values())


def _summarize_api_records_for_query(
    api_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize embedding/generator totals, call counts, retries, and missing-usage flags from per-attempt records."""
    emb_records = [r for r in api_records if r.get("api_call_type") == "embedding"]
    gen_records = [r for r in api_records if r.get("api_call_type") == "generator"]

    emb_calls = len(emb_records)
    emb_tokens: int | None = None
    emb_source = "not_executed"
    if emb_calls > 0:
        emb_vals = []
        missing_emb = False
        for er in emb_records:
            tok = er.get("normalized_tokens") or er
            ev = _opt_int(tok.get("embedding_tokens"))
            if ev is None:
                missing_emb = True
            else:
                emb_vals.append(ev)
            if tok.get("token_source") and tok.get("token_source") != "unavailable":
                emb_source = str(tok.get("token_source"))
        if missing_emb and not emb_vals:
            emb_tokens = None
            emb_source = "unavailable"
        elif missing_emb:
            emb_tokens = None
        else:
            emb_tokens = sum(emb_vals)
            if emb_source == "not_executed":
                emb_source = "api_usage_metadata"

    llm_calls = len(gen_records)
    llm_retries = sum(
        1
        for gr in gen_records
        if int(gr.get("attempt_number") or 1) > 1 or gr.get("request_status") == "retried"
    )

    p_vals: list[int] = []
    o_vals: list[int] = []
    r_vals: list[int] = []
    t_vals: list[int] = []
    tu_vals: list[int] = []
    c_vals: list[int] = []
    in_mod: dict[str, int] = {}
    out_mod: dict[str, int] = {}
    raw_usage: dict[str, Any] | None = None
    missing_gen_attempts = 0
    missing_reasoning_attempts = 0

    for gr in gen_records:
        tok = gr.get("normalized_tokens") or gr
        pt = _opt_int(tok.get("prompt_tokens"))
        ot = _opt_int(tok.get("output_tokens"))
        rt = _opt_int(tok.get("reasoning_tokens"))
        tt = _opt_int(tok.get("total_tokens"))
        tut = _opt_int(tok.get("tool_use_prompt_tokens"))
        ct = _opt_int(tok.get("cached_content_tokens"))
        if pt is None or ot is None or tt is None:
            missing_gen_attempts += 1
        if pt is not None:
            p_vals.append(pt)
        if ot is not None:
            o_vals.append(ot)
        if rt is not None:
            r_vals.append(rt)
        else:
            missing_reasoning_attempts += 1
        if tt is not None:
            t_vals.append(tt)
        if tut is not None:
            tu_vals.append(tut)
        if ct is not None:
            c_vals.append(ct)
        _merge_modality_maps(in_mod, tok.get("prompt_tokens_details"))
        _merge_modality_maps(out_mod, tok.get("candidates_tokens_details"))
        if isinstance(gr.get("raw_usage_metadata"), dict):
            raw_usage = dict(gr["raw_usage_metadata"])

    prompt_tokens = sum(p_vals) if p_vals else None
    output_tokens = sum(o_vals) if o_vals else None
    # A component total is complete only when every provider attempt returned that component.
    reasoning_tokens = (
        sum(r_vals) if (r_vals and missing_reasoning_attempts == 0) else None
    )
    total_tokens = sum(t_vals) if (t_vals and missing_gen_attempts == 0) else None
    tool_use_prompt_tokens = sum(tu_vals) if tu_vals else None
    cached_content_tokens = sum(c_vals) if c_vals else None

    if llm_calls == 0:
        reconciliation = {
            "api_reported_total": None,
            "locally_calculated_total": None,
            "difference": None,
            "status": "not_applicable",
        }
    elif missing_gen_attempts > 0 or missing_reasoning_attempts > 0:
        reconciliation = {
            "api_reported_total": total_tokens,
            "locally_calculated_total": None,
            "difference": None,
            "status": "incomplete_metadata",
        }
    else:
        reconciliation = reconcile_generator_tokens(
            prompt_tokens=prompt_tokens,
            visible_output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            api_reported_total=total_tokens,
            tool_use_prompt_tokens=tool_use_prompt_tokens,
        )

    any_error = any(r.get("request_status") == "error" for r in api_records)
    any_success = any(
        r.get("api_call_type") == "generator" and r.get("request_status") in {"success", "retried"}
        for r in api_records
    )
    gen_model = next(
        (str(r["model"]) for r in reversed(gen_records) if r.get("model")),
        "",
    )
    emb_model = next(
        (str(r["model"]) for r in emb_records if r.get("model")),
        "",
    )
    return {
        "embedding_calls": emb_calls,
        "embedding_tokens": emb_tokens,
        "embedding_token_source": emb_source,
        "llm_calls": llm_calls,
        "llm_retries": llm_retries,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "tool_use_prompt_tokens": tool_use_prompt_tokens,
        "cached_content_tokens": cached_content_tokens,
        "prompt_tokens_details": in_mod or None,
        "candidates_tokens_details": out_mod or None,
        "raw_usage_metadata": raw_usage,
        "reconciliation": reconciliation,
        "missing_gen_attempts": missing_gen_attempts,
        "has_error_without_recovery": any_error and not any_success,
        "model_used": gen_model,
        "embed_model": emb_model,
    }


def _extract_run_fields(run: Any, *, settings: Settings | None = None) -> dict[str, Any]:
    """Normalize a LangSmith Run object into traceable anonymized metric fields."""
    cfg = settings or get_settings()
    extra = getattr(run, "extra", None) or {}
    if not isinstance(extra, dict):
        extra = {}
    # SmithDB exposes metadata as a first-class run field.
    metadata = getattr(run, "metadata", None) or extra.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}
    outputs = getattr(run, "outputs", None) or {}
    if not isinstance(outputs, dict):
        outputs = {}

    usage = metadata.get("token_usage") or outputs.get("token_usage") or {}
    if not isinstance(usage, dict) and isinstance(outputs.get("metadata"), dict):
        usage = outputs["metadata"].get("token_usage") or {}
    if not isinstance(usage, dict):
        usage = {}

    run_id = str(getattr(run, "id", ""))
    request_id = str(metadata.get("request_id") or run_id)
    conversation_id_raw = metadata.get("conversation_id") or outputs.get("conversation_id")
    conversation_id = str(conversation_id_raw) if conversation_id_raw else None

    prompt_tokens = _opt_int(
        usage["prompt_tokens"]
        if "prompt_tokens" in usage
        else getattr(run, "prompt_tokens", None)
    )
    output_tokens = _opt_int(
        usage["output_tokens"]
        if "output_tokens" in usage
        else getattr(run, "completion_tokens", None)
    )
    # Authoritative Gemini totalTokenCount (never overwrite or fabricate).
    total_tokens = _opt_int(
        usage["total_tokens"]
        if "total_tokens" in usage
        else getattr(run, "total_tokens", None)
    )
    # Direct thoughtsTokenCount only (no subtraction fallback).
    if "reasoning_tokens" in usage:
        reasoning_tokens = _opt_int(usage.get("reasoning_tokens"))
    elif "thinking_tokens" in usage:
        reasoning_tokens = _opt_int(usage.get("thinking_tokens"))
    else:
        reasoning_tokens = None

    tool_use_prompt_tokens = _opt_int(usage.get("tool_use_prompt_tokens"))
    cached_content_tokens = _opt_int(usage.get("cached_content_tokens"))
    prompt_tokens_details = (
        dict(usage["prompt_tokens_details"])
        if isinstance(usage.get("prompt_tokens_details"), dict)
        else None
    )
    candidates_tokens_details = (
        dict(usage["candidates_tokens_details"])
        if isinstance(usage.get("candidates_tokens_details"), dict)
        else None
    )
    raw_usage_metadata = (
        dict(usage["raw_usage_metadata"])
        if isinstance(usage.get("raw_usage_metadata"), dict)
        else None
    )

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

    has_error = bool(getattr(run, "error", None))
    cache_status = str(metadata.get("cache_status") or "miss")
    if "embedding_calls" in usage or "embedding_calls" in metadata:
        embedding_calls = int(usage.get("embedding_calls") or metadata.get("embedding_calls") or 0)
    else:
        has_gen_tok = (total_tokens or 0) > 0
        embedding_calls = 1 if (has_gen_tok or cache_status == "semantic") else 0

    if "embedding_tokens" in usage:
        embedding_tokens = _opt_int(usage.get("embedding_tokens"))
        token_source = str(usage.get("token_source") or "api_usage_metadata")
    elif "embedding_tokens" in metadata:
        embedding_tokens = _opt_int(metadata.get("embedding_tokens"))
        token_source = str(metadata.get("token_source") or "api_usage_metadata")
    elif embedding_calls == 0:
        # Retrieval did not execute (e.g. exact cache or blocked input) -> verified 0 embedding tokens.
        embedding_tokens = 0
        token_source = "not_executed"
    else:
        # Embedding ran without recorded token metadata -> explicit unknown (never fabricate).
        embedding_tokens = None
        token_source = "unavailable"

    if "llm_calls" in usage or "llm_calls" in metadata:
        llm_calls = int(usage.get("llm_calls") or metadata.get("llm_calls") or 0)
    else:
        llm_calls = 1 if (total_tokens or 0) > 0 else 0

    llm_retries = int(usage.get("llm_retries") or metadata.get("llm_retries") or 0)
    model_used = str(metadata.get("model_used") or "")
    embed_model = str(metadata.get("embed_model") or cfg.gemini_embed_model or "gemini-embedding-001")
    effective_gen_model = model_used or cfg.gemini_model
    active_tier = normalize_pricing_tier(str(metadata.get("pricing_tier") or cfg.gemini_pricing_tier))

    # Prefer explicit per-call records attached by pipeline (deduplicated cleanly).
    raw_api_records = metadata.get("api_usage_records") or []
    api_usage_records: list[dict[str, Any]] = []
    if isinstance(raw_api_records, list) and raw_api_records:
        api_usage_records = deduplicate_api_usage_records(
            [dict(r) for r in raw_api_records if isinstance(r, dict)]
        )
        per_attempt = _summarize_api_records_for_query(api_usage_records)
        if per_attempt["embedding_calls"] > 0:
            embedding_calls = max(embedding_calls, per_attempt["embedding_calls"])
            if embedding_tokens is None and per_attempt["embedding_tokens"] is not None:
                embedding_tokens = per_attempt["embedding_tokens"]
                token_source = per_attempt["embedding_token_source"]
        if per_attempt["llm_calls"] > 0:
            llm_calls = max(llm_calls, per_attempt["llm_calls"])
            llm_retries = max(llm_retries, per_attempt["llm_retries"])
            if prompt_tokens is None and per_attempt["prompt_tokens"] is not None:
                prompt_tokens = per_attempt["prompt_tokens"]
            if output_tokens is None and per_attempt["output_tokens"] is not None:
                output_tokens = per_attempt["output_tokens"]
            if reasoning_tokens is None and per_attempt["reasoning_tokens"] is not None:
                reasoning_tokens = per_attempt["reasoning_tokens"]
            if total_tokens is None and per_attempt["total_tokens"] is not None:
                total_tokens = per_attempt["total_tokens"]
            if tool_use_prompt_tokens is None and per_attempt["tool_use_prompt_tokens"] is not None:
                tool_use_prompt_tokens = per_attempt["tool_use_prompt_tokens"]
            if cached_content_tokens is None and per_attempt["cached_content_tokens"] is not None:
                cached_content_tokens = per_attempt["cached_content_tokens"]
            if prompt_tokens_details is None and per_attempt["prompt_tokens_details"] is not None:
                prompt_tokens_details = per_attempt["prompt_tokens_details"]
            if candidates_tokens_details is None and per_attempt["candidates_tokens_details"] is not None:
                candidates_tokens_details = per_attempt["candidates_tokens_details"]
            if raw_usage_metadata is None and per_attempt["raw_usage_metadata"] is not None:
                raw_usage_metadata = per_attempt["raw_usage_metadata"]
        reconciliation = per_attempt["reconciliation"]
    else:
        ts_str = start_time.isoformat() if start_time else ""
        u_id = str(metadata.get("user_hash") or "anonymous")
        if embedding_calls > 0:
            emb_cost_res = calculate_api_call_cost(
                model_name=embed_model,
                api_call_type="embedding",
                embedding_tokens=embedding_tokens,
                pricing_tier=active_tier,
            )
            api_usage_records.append(
                {
                    "request_id": request_id,
                    "user_id": u_id,
                    "conversation_id": conversation_id,
                    "provider": "google",
                    "model": embed_model,
                    "api_call_type": "embedding",
                    "attempt_number": 1,
                    "request_status": "error" if has_error else "success",
                    "usage_available": embedding_tokens is not None,
                    "raw_usage_metadata": usage.get("embedding_raw_usage_metadata"),
                    "normalized_tokens": {
                        "embedding_tokens": embedding_tokens,
                        "token_source": token_source,
                    },
                    "estimated_cost_usd": emb_cost_res["total_cost_usd"],
                    "paid_tier_estimated_cost_usd": emb_cost_res["paid_tier_estimated_cost_usd"],
                    "verified_billing_cost_usd": None,
                    "cost_status": emb_cost_res["cost_status"],
                    "pricing_tier": emb_cost_res["pricing_tier"],
                    "timestamp": ts_str,
                    "sync_source": "langsmith",
                }
            )
        if llm_calls > 0 or (total_tokens is not None and total_tokens > 0):
            gen_cost_res = calculate_api_call_cost(
                model_name=effective_gen_model,
                api_call_type="generator",
                prompt_tokens=prompt_tokens,
                visible_output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                cached_content_tokens=cached_content_tokens,
                tool_use_prompt_tokens=tool_use_prompt_tokens,
                pricing_tier=active_tier,
            )
            api_usage_records.append(
                {
                    "request_id": request_id,
                    "user_id": u_id,
                    "conversation_id": conversation_id,
                    "provider": "google",
                    "model": effective_gen_model,
                    "api_call_type": "generator",
                    "attempt_number": 1,
                    "request_status": "error" if has_error else ("retried" if llm_retries > 0 else "success"),
                    "usage_available": total_tokens is not None or prompt_tokens is not None,
                    "raw_usage_metadata": raw_usage_metadata,
                    "normalized_tokens": {
                        "prompt_tokens": prompt_tokens,
                        "output_tokens": output_tokens,
                        "reasoning_tokens": reasoning_tokens,
                        "total_tokens": total_tokens,
                        "tool_use_prompt_tokens": tool_use_prompt_tokens,
                        "cached_content_tokens": cached_content_tokens,
                        "prompt_tokens_details": prompt_tokens_details,
                        "candidates_tokens_details": candidates_tokens_details,
                    },
                    "estimated_cost_usd": gen_cost_res["total_cost_usd"],
                    "paid_tier_estimated_cost_usd": gen_cost_res["paid_tier_estimated_cost_usd"],
                    "verified_billing_cost_usd": None,
                    "cost_status": gen_cost_res["cost_status"],
                    "pricing_tier": gen_cost_res["pricing_tier"],
                    "timestamp": ts_str,
                    "sync_source": "langsmith",
                }
            )
        # Reconciliation ONLY on generator request (never mix embedding into generator reconciliation).
        has_generator = llm_calls > 0 or (total_tokens is not None and total_tokens > 0)
        reconciliation = (
            reconcile_generator_tokens(
                prompt_tokens=prompt_tokens,
                visible_output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                api_reported_total=total_tokens,
                tool_use_prompt_tokens=tool_use_prompt_tokens,
            )
            if has_generator
            else {
                "api_reported_total": None,
                "locally_calculated_total": None,
                "difference": None,
                "status": "not_applicable",
            }
        )

    has_generator = llm_calls > 0 or (total_tokens is not None and total_tokens > 0)

    combined_input_tokens = (
        (embedding_tokens + (prompt_tokens or 0))
        if (embedding_tokens is not None and (prompt_tokens is not None or llm_calls == 0))
        else None
    )
    combined_total_tokens = (
        (embedding_tokens + (total_tokens or 0))
        if (embedding_tokens is not None and (total_tokens is not None or llm_calls == 0))
        else None
    )
    gemini_output_tokens = (
        (output_tokens + reasoning_tokens)
        if (output_tokens is not None and reasoning_tokens is not None)
        else None
    )

    # Calculate per-request cost strictly via centralized pricing catalog.
    emb_cost_info = (
        calculate_api_call_cost(
            model_name=embed_model,
            api_call_type="embedding",
            embedding_tokens=embedding_tokens,
            pricing_tier=active_tier,
        )
        if embedding_calls > 0
        else {
            "cost_status": "complete",
            "embedding_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "paid_tier_embedding_cost_usd": 0.0,
            "paid_tier_estimated_cost_usd": 0.0,
        }
    )
    gen_cost_info = (
        calculate_api_call_cost(
            model_name=effective_gen_model,
            api_call_type="generator",
            prompt_tokens=prompt_tokens,
            visible_output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_content_tokens=cached_content_tokens,
            tool_use_prompt_tokens=tool_use_prompt_tokens,
            pricing_tier=active_tier,
        )
        if has_generator
        else {
            "cost_status": "complete",
            "non_cached_input_cost_usd": 0.0,
            "cached_input_cost_usd": 0.0,
            "generator_input_cost_usd": 0.0,
            "generator_output_cost_usd": 0.0,
            "total_cost_usd": 0.0,
            "paid_tier_non_cached_input_cost_usd": 0.0,
            "paid_tier_cached_input_cost_usd": 0.0,
            "paid_tier_generator_input_cost_usd": 0.0,
            "paid_tier_generator_output_cost_usd": 0.0,
            "paid_tier_estimated_cost_usd": 0.0,
        }
    )

    tags = list(getattr(run, "tags", None) or [])
    feedback_stats = getattr(run, "feedback_stats", None) or {}
    if not isinstance(feedback_stats, dict):
        feedback_stats = {}

    def feedback_average(key: str) -> float | None:
        stat = feedback_stats.get(key)
        if isinstance(stat, dict) and stat.get("avg") is not None:
            try:
                return float(stat["avg"])
            except (TypeError, ValueError):
                return None
        return None

    thumbs_score: float | None = None
    thumbs_score = feedback_average("user_thumbs")

    faithfulness_score: float | None = None
    faithfulness_score = feedback_average("online_faithfulness")

    relevancy_score: float | None = None
    relevancy_score = feedback_average("online_answer_relevancy")

    retrieval_stats = metadata.get("retrieval_stats") or {}
    if not isinstance(retrieval_stats, dict):
        retrieval_stats = {}
    stage_timings = metadata.get("stage_timings_ms") or {}
    if not isinstance(stage_timings, dict):
        stage_timings = {}
    performance_metrics = {
        "stage_timings_ms": {
            str(k): float(v) for k, v in stage_timings.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) >= 0
        },
        "embedding_latency_ms": (
            float(metadata["embedding_latency_ms"])
            if isinstance(metadata.get("embedding_latency_ms"), (int, float)) else None
        ),
        "vector_search_latency_ms": (
            float(metadata["vector_search_latency_ms"])
            if isinstance(metadata.get("vector_search_latency_ms"), (int, float)) else None
        ),
        "generation_duration_ms": (
            float(metadata["generation_generation_duration_ms"])
            if isinstance(metadata.get("generation_generation_duration_ms"), (int, float)) else None
        ),
        "model_ttft_ms": (
            float(metadata["generation_model_ttft_ms"])
            if isinstance(metadata.get("generation_model_ttft_ms"), (int, float)) else None
        ),
        "inter_chunk_avg_ms": (
            float(metadata["generation_inter_chunk_avg_ms"])
            if isinstance(metadata.get("generation_inter_chunk_avg_ms"), (int, float)) else None
        ),
        "inter_chunk_p95_ms": (
            float(metadata["generation_inter_chunk_p95_ms"])
            if isinstance(metadata.get("generation_inter_chunk_p95_ms"), (int, float)) else None
        ),
        "streaming_metadata_available": metadata.get("generation_streaming_metadata_available"),
    }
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
    raw_chunk_scores = [
        float(score) for score in (retrieval_stats.get("raw_chunk_scores") or [])
        if isinstance(score, (int, float)) and not isinstance(score, bool)
    ]
    kept_chunk_scores = [
        float(score) for score in (retrieval_stats.get("kept_chunk_scores") or scores_from_sources)
        if isinstance(score, (int, float)) and not isinstance(score, bool)
    ]
    context_pruned = "context_pruned" in flags
    not_found_hit = (
        blocked_reason == "not_found"
        or "not_found_in_context" in flags
        or "low_retrieval_score" in flags
    )

    return {
        "run_id": run_id,
        "request_id": request_id,
        "conversation_id": conversation_id,
        "run_url": str(getattr(run, "url", "") or ""),
        "timestamp": start_time.isoformat() if start_time else "",
        "latency_ms": latency_ms,
        **performance_metrics,
        "error_type": str(metadata.get("error_type") or outputs.get("error_type") or ""),
        "retry_count": llm_retries,
        "request_status": "error" if has_error else "success",
        "embedding_tokens": embedding_tokens,
        "embedding_token_source": token_source,
        "prompt_tokens": prompt_tokens,
        "combined_input_tokens": combined_input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "gemini_output_tokens": gemini_output_tokens,
        "total_tokens": total_tokens,
        "combined_total_tokens": combined_total_tokens,
        "tool_use_prompt_tokens": tool_use_prompt_tokens,
        "cached_content_tokens": cached_content_tokens,
        "prompt_tokens_details": prompt_tokens_details,
        "candidates_tokens_details": candidates_tokens_details,
        "raw_usage_metadata": raw_usage_metadata,
        "reconciliation": reconciliation,
        "api_usage_records": api_usage_records,
        "embedding_calls": embedding_calls,
        "llm_calls": llm_calls,
        "total_api_calls": embedding_calls + llm_calls,
        "llm_retries": llm_retries,
        "emb_cost_info": emb_cost_info,
        "gen_cost_info": gen_cost_info,
        "embed_model": embed_model,
        "model_used": model_used,
        "kept_chunks": kept_chunks,
        "raw_chunks": raw_chunks,
        "best_score": float(best_score) if best_score is not None else None,
        "avg_chunk_score": float(avg_chunk_score) if avg_chunk_score is not None else None,
        "raw_chunk_scores": raw_chunk_scores,
        "kept_chunk_scores": kept_chunk_scores,
        "context_pruned": context_pruned,
        "not_found_hit": not_found_hit,
        "error": has_error,
        "_from_langsmith": True,
        "blocked": blocked_reason is not None and blocked_reason not in {"greeting", "courtesy"},
        "blocked_reason": blocked_reason,
        "quota_blocked": "quota_exceeded" in flags or blocked_reason == "quota_exceeded",
        "cache_status": cache_status,
        "user_hash": str(metadata.get("user_hash") or "anonymous"),
        "flags": flags,
        "tags": tags,
        "thumbs_score": thumbs_score,
        "faithfulness_score": faithfulness_score,
        "relevancy_score": relevancy_score,
        "policy_correctness_score": feedback_average("online_policy_correctness"),
        "citation_quality_score": feedback_average("online_citation_quality"),
        "safe_refusal_score": feedback_average("online_safe_refusal"),
    }


def merge_and_deduplicate_runs(
    langsmith_runs: list[Any],
    direct_gemini_records: list[dict[str, Any]] | None = None,
    *,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Convert telemetry sources into deduplicated query records (never double-counting a request)."""
    cfg = settings or get_settings()
    active_tier = normalize_pricing_tier(cfg.gemini_pricing_tier)
    by_request: dict[str, dict[str, Any]] = {}

    for run in langsmith_runs:
        norm = _extract_run_fields(run, settings=cfg)
        req_id = norm["request_id"]
        by_request[req_id] = norm

    if direct_gemini_records:
        # Group incoming Gemini SDK records by request_id; deduplicate & recompute totals accurately.
        for raw_rec in direct_gemini_records:
            req_id = str(raw_rec.get("request_id") or "")
            if not req_id:
                continue
            call_type = str(raw_rec.get("api_call_type") or "generator")
            attempt = int(raw_rec.get("attempt_number") or 1)
            provider = str(raw_rec.get("provider") or "google").lower()

            if req_id in by_request:
                existing = by_request[req_id]
                existing_keys = {
                    (
                        str(r.get("provider") or "google").lower(),
                        str(r.get("request_id") or req_id),
                        str(r.get("api_call_type") or "generator"),
                        int(r.get("attempt_number") or 1),
                    )
                    for r in existing.get("api_usage_records", [])
                }
                if (provider, req_id, call_type, attempt) in existing_keys:
                    # Same request+attempt synced from both Gemini and LangSmith -> deduplicate!
                    existing["api_usage_records"] = deduplicate_api_usage_records(
                        existing.get("api_usage_records", []) + [raw_rec]
                    )
                    continue

                existing["api_usage_records"] = deduplicate_api_usage_records(
                    existing.get("api_usage_records", []) + [raw_rec]
                )
                recomputed = _summarize_api_records_for_query(existing["api_usage_records"])
                if recomputed["embedding_calls"] > 0:
                    existing["embedding_calls"] = recomputed["embedding_calls"]
                    existing["embedding_tokens"] = recomputed["embedding_tokens"]
                    existing["embedding_token_source"] = recomputed["embedding_token_source"]
                    if recomputed["embed_model"]:
                        existing["embed_model"] = recomputed["embed_model"]
                if recomputed["llm_calls"] > 0:
                    existing["llm_calls"] = recomputed["llm_calls"]
                    existing["llm_retries"] = recomputed["llm_retries"]
                    existing["prompt_tokens"] = recomputed["prompt_tokens"]
                    existing["output_tokens"] = recomputed["output_tokens"]
                    existing["reasoning_tokens"] = recomputed["reasoning_tokens"]
                    existing["total_tokens"] = recomputed["total_tokens"]
                    existing["tool_use_prompt_tokens"] = recomputed["tool_use_prompt_tokens"]
                    existing["cached_content_tokens"] = recomputed["cached_content_tokens"]
                    existing["prompt_tokens_details"] = recomputed["prompt_tokens_details"]
                    existing["candidates_tokens_details"] = recomputed["candidates_tokens_details"]
                    if recomputed["raw_usage_metadata"] is not None:
                        existing["raw_usage_metadata"] = recomputed["raw_usage_metadata"]
                    existing["reconciliation"] = recomputed["reconciliation"]
                    if recomputed["model_used"]:
                        existing["model_used"] = recomputed["model_used"]
                existing["total_api_calls"] = existing["embedding_calls"] + existing["llm_calls"]
                existing["combined_input_tokens"] = (
                    (existing["embedding_tokens"] + (existing["prompt_tokens"] or 0))
                    if (
                        existing["embedding_tokens"] is not None
                        and (existing["prompt_tokens"] is not None or existing["llm_calls"] == 0)
                    )
                    else None
                )
                existing["combined_total_tokens"] = (
                    (existing["embedding_tokens"] + (existing["total_tokens"] or 0))
                    if (
                        existing["embedding_tokens"] is not None
                        and (existing["total_tokens"] is not None or existing["llm_calls"] == 0)
                    )
                    else None
                )
                existing["gemini_output_tokens"] = (
                    (existing["output_tokens"] + existing["reasoning_tokens"])
                    if (
                        existing["output_tokens"] is not None
                        and existing["reasoning_tokens"] is not None
                    )
                    else None
                )
                if not existing.get("_from_langsmith"):
                    existing["error"] = recomputed["has_error_without_recovery"]
                else:
                    existing["error"] = bool(
                        existing.get("error") or recomputed["has_error_without_recovery"]
                    )
            else:
                # Synthesize normalized run record from standalone direct Gemini record
                tok_payload = raw_rec.get("normalized_tokens") or raw_rec
                model_name = str(raw_rec.get("model") or "")
                req_status = str(raw_rec.get("request_status") or "success")
                has_err = req_status == "error"
                is_retried = req_status == "retried"
                if call_type == "embedding":
                    emb_tok = _opt_int(tok_payload.get("embedding_tokens"))
                    cost_info = calculate_api_call_cost(
                        model_name=model_name or cfg.gemini_embed_model,
                        api_call_type="embedding",
                        embedding_tokens=emb_tok,
                        pricing_tier=active_tier,
                    )
                    by_request[req_id] = {
                        "_from_langsmith": False,
                        "run_id": req_id,
                        "request_id": req_id,
                        "conversation_id": raw_rec.get("conversation_id"),
                        "run_url": "",
                        "timestamp": str(raw_rec.get("timestamp") or ""),
                        "latency_ms": 0.0,
                        "embedding_tokens": emb_tok,
                        "embedding_token_source": str(
                            tok_payload.get("token_source") or "api_usage_metadata"
                        ),
                        "prompt_tokens": 0,
                        "combined_input_tokens": emb_tok,
                        "output_tokens": 0,
                        "reasoning_tokens": 0,
                        "gemini_output_tokens": 0,
                        "total_tokens": 0,
                        "combined_total_tokens": emb_tok,
                        "tool_use_prompt_tokens": None,
                        "cached_content_tokens": None,
                        "prompt_tokens_details": None,
                        "candidates_tokens_details": None,
                        "raw_usage_metadata": raw_rec.get("raw_usage_metadata"),
                        "reconciliation": {
                            "api_reported_total": None,
                            "locally_calculated_total": None,
                            "difference": None,
                            "status": "not_applicable",
                        },
                        "api_usage_records": [raw_rec],
                        "embedding_calls": 1,
                        "llm_calls": 0,
                        "total_api_calls": 1,
                        "llm_retries": 0,
                        "emb_cost_info": cost_info,
                        "gen_cost_info": {"cost_status": "complete", "total_cost_usd": 0.0},
                        "embed_model": model_name,
                        "model_used": "",
                        "kept_chunks": 0,
                        "raw_chunks": 0,
                        "best_score": None,
                        "avg_chunk_score": None,
                        "context_pruned": False,
                        "not_found_hit": False,
                        "error": has_err,
                        "blocked": False,
                        "blocked_reason": None,
                        "quota_blocked": False,
                        "cache_status": "miss",
                        "user_hash": str(raw_rec.get("user_id") or "anonymous"),
                        "flags": [],
                        "tags": [],
                        "thumbs_score": None,
                        "faithfulness_score": None,
                        "relevancy_score": None,
                    }
                else:
                    p_tok = _opt_int(tok_payload.get("prompt_tokens"))
                    o_tok = _opt_int(tok_payload.get("output_tokens"))
                    r_tok = _opt_int(tok_payload.get("reasoning_tokens"))
                    t_tok = _opt_int(tok_payload.get("total_tokens"))
                    tu_tok = _opt_int(tok_payload.get("tool_use_prompt_tokens"))
                    c_tok = _opt_int(tok_payload.get("cached_content_tokens"))
                    cost_info = calculate_api_call_cost(
                        model_name=model_name or cfg.gemini_model,
                        api_call_type="generator",
                        prompt_tokens=p_tok,
                        visible_output_tokens=o_tok,
                        reasoning_tokens=r_tok,
                        cached_content_tokens=c_tok,
                        tool_use_prompt_tokens=tu_tok,
                        pricing_tier=active_tier,
                    )
                    by_request[req_id] = {
                        "_from_langsmith": False,
                        "run_id": req_id,
                        "request_id": req_id,
                        "conversation_id": raw_rec.get("conversation_id"),
                        "run_url": "",
                        "timestamp": str(raw_rec.get("timestamp") or ""),
                        "latency_ms": 0.0,
                        "embedding_tokens": 0,
                        "embedding_token_source": "not_executed",
                        "prompt_tokens": p_tok,
                        "combined_input_tokens": p_tok,
                        "output_tokens": o_tok,
                        "reasoning_tokens": r_tok,
                        "gemini_output_tokens": (
                            (o_tok + r_tok) if (o_tok is not None and r_tok is not None) else None
                        ),
                        "total_tokens": t_tok,
                        "combined_total_tokens": t_tok,
                        "tool_use_prompt_tokens": tu_tok,
                        "cached_content_tokens": c_tok,
                        "prompt_tokens_details": tok_payload.get("prompt_tokens_details"),
                        "candidates_tokens_details": tok_payload.get("candidates_tokens_details"),
                        "raw_usage_metadata": raw_rec.get("raw_usage_metadata"),
                        "reconciliation": reconcile_generator_tokens(
                            prompt_tokens=p_tok,
                            visible_output_tokens=o_tok,
                            reasoning_tokens=r_tok,
                            api_reported_total=t_tok,
                            tool_use_prompt_tokens=tu_tok,
                        ),
                        "api_usage_records": [raw_rec],
                        "embedding_calls": 0,
                        "llm_calls": 1,
                        "total_api_calls": 1,
                        "llm_retries": 1 if (is_retried or attempt > 1) else 0,
                        "emb_cost_info": {"cost_status": "complete", "total_cost_usd": 0.0},
                        "gen_cost_info": cost_info,
                        "embed_model": "",
                        "model_used": model_name,
                        "kept_chunks": 0,
                        "raw_chunks": 0,
                        "best_score": None,
                        "avg_chunk_score": None,
                        "context_pruned": False,
                        "not_found_hit": False,
                        "error": has_err,
                        "blocked": False,
                        "blocked_reason": None,
                        "quota_blocked": False,
                        "cache_status": "miss",
                        "user_hash": str(raw_rec.get("user_id") or "anonymous"),
                        "flags": [],
                        "tags": [],
                        "thumbs_score": None,
                        "faithfulness_score": None,
                        "relevancy_score": None,
                    }

    return list(by_request.values())


def summarize_normalized_runs(
    records: list[dict[str, Any]],
    *,
    hours: int = 168,
    pricing_tier: str = "standard",
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    cached_input_cost_per_1m: float | None = None,
    embed_cost_per_1m: float | None = None,
    default_llm_model: str = "gemini-2.5-flash",
    default_embed_model: str = "gemini-embedding-001",
) -> dict[str, Any]:
    """Aggregate deduplicated query records into verified token, reconciliation, and cost metrics."""
    active_tier = normalize_pricing_tier(pricing_tier)
    # Deduplicate by canonical request_id so each distinct user query counts once.
    deduped: dict[str, dict[str, Any]] = {}
    for rec in records:
        req_id = str(rec.get("request_id") or rec.get("run_id") or id(rec))
        if req_id not in deduped:
            deduped[req_id] = rec
    query_records = list(deduped.values())

    distinct_queries = len(query_records)
    successful_requests = sum(1 for r in query_records if not r.get("error"))
    failed_requests = sum(1 for r in query_records if r.get("error"))
    conversation_ids = {
        str(r["conversation_id"])
        for r in query_records
        if r.get("conversation_id")
    }
    total_conversations: int | None = len(conversation_ids) if conversation_ids else None

    latencies = [r["latency_ms"] for r in query_records if r.get("latency_ms", 0) > 0]
    ttft_values = [float(r["model_ttft_ms"]) for r in query_records if r.get("model_ttft_ms") is not None]
    inter_chunk_values = [float(r["inter_chunk_avg_ms"]) for r in query_records if r.get("inter_chunk_avg_ms") is not None]
    generation_values = [float(r["generation_duration_ms"]) for r in query_records if r.get("generation_duration_ms") is not None]
    stage_keys = sorted({k for r in query_records for k in (r.get("stage_timings_ms") or {})})
    stage_latency_summary = {
        key: {
            "avg_ms": round(sum(float((r.get("stage_timings_ms") or {})[key]) for r in query_records if key in (r.get("stage_timings_ms") or {})) / sum(1 for r in query_records if key in (r.get("stage_timings_ms") or {})), 2),
            "samples": sum(1 for r in query_records if key in (r.get("stage_timings_ms") or {})),
        }
        for key in stage_keys
    }
    error_categories: dict[str, int] = {}
    for r in query_records:
        if r.get("error"):
            category = str(r.get("error_type") or "unknown")
            error_categories[category] = error_categories.get(category, 0) + 1
    streaming_samples = sum(1 for r in query_records if r.get("streaming_metadata_available") is True)
    embedding_stage_values = [float(r["embedding_latency_ms"]) for r in query_records if r.get("embedding_latency_ms") is not None]
    vector_stage_values = [float(r["vector_search_latency_ms"]) for r in query_records if r.get("vector_search_latency_ms") is not None]
    exact_cache_records = [r for r in query_records if r.get("cache_status") == "exact"]
    semantic_cache_records = [r for r in query_records if r.get("cache_status") == "semantic"]
    cache_hit_latencies = [float(r["latency_ms"]) for r in query_records if r.get("cache_status") in {"exact", "semantic"} and float(r.get("latency_ms") or 0) > 0]
    cache_miss_latencies = [float(r["latency_ms"]) for r in query_records if r.get("cache_status") not in {"exact", "semantic"} and float(r.get("latency_ms") or 0) > 0]

    # Separate API call counters vs query counters
    total_embedding_calls = sum(
        int(r.get("embedding_calls", 1 if (r.get("total_tokens") or 0) > 0 else 0))
        for r in query_records
    )
    total_generator_calls = sum(
        int(r.get("llm_calls", 1 if (r.get("total_tokens") or 0) > 0 else 0))
        for r in query_records
    )
    total_api_calls = total_embedding_calls + total_generator_calls
    llm_retries = sum(int(r.get("llm_retries", 0)) for r in query_records)

    # A. Retrieval / Embedding token aggregation (preserve unknown when missing!)
    emb_missing_count = 0
    emb_call_known_vals: list[int] = []
    for r in query_records:
        ec = int(r.get("embedding_calls", 0))
        et = r.get("embedding_tokens")
        if ec > 0 and et is None:
            emb_missing_count += 1
        elif ec > 0 and et is not None:
            emb_call_known_vals.append(int(et))

    embedding_metadata_complete = emb_missing_count == 0
    if emb_missing_count > 0:
        # A partial sum must never be presented as the complete embedding total.
        total_embedding_tokens: int | None = None
    elif total_embedding_calls == 0:
        total_embedding_tokens = 0
    else:
        total_embedding_tokens = sum(emb_call_known_vals)

    # B. Generator / LLM token aggregation (strictly no fabrication of missing fields!)
    prompt_vals = [int(r["prompt_tokens"]) for r in query_records if r.get("prompt_tokens") is not None]
    output_vals = [int(r["output_tokens"]) for r in query_records if r.get("output_tokens") is not None]
    gen_total_vals = [int(r["total_tokens"]) for r in query_records if r.get("total_tokens") is not None]
    reas_vals = [
        int(r["reasoning_tokens"]) for r in query_records if r.get("reasoning_tokens") is not None
    ]
    tool_vals = [
        int(r["tool_use_prompt_tokens"])
        for r in query_records
        if r.get("tool_use_prompt_tokens") is not None
    ]
    cached_vals = [
        int(r["cached_content_tokens"])
        for r in query_records
        if r.get("cached_content_tokens") is not None
    ]

    gen_calls_with_missing_usage = 0
    gen_calls_with_missing_reasoning = 0
    for request in query_records:
        provider_attempts = [
            attempt for attempt in (request.get("api_usage_records") or [])
            if isinstance(attempt, dict) and attempt.get("api_call_type") == "generator"
        ]
        if provider_attempts:
            gen_calls_with_missing_usage += sum(
                1 for attempt in provider_attempts
                if _opt_int((attempt.get("normalized_tokens") or attempt).get("total_tokens")) is None
            )
            gen_calls_with_missing_reasoning += sum(
                1 for attempt in provider_attempts
                if _opt_int((attempt.get("normalized_tokens") or attempt).get("reasoning_tokens")) is None
            )
        elif int(request.get("llm_calls", 0)) > 0 or request.get("total_tokens") is not None:
            if request.get("total_tokens") is None:
                gen_calls_with_missing_usage += 1
            if request.get("reasoning_tokens") is None:
                gen_calls_with_missing_reasoning += 1

    total_prompt = sum(prompt_vals)
    total_output = sum(output_vals)
    total_generator_tokens = sum(gen_total_vals)
    generator_metadata_complete = gen_calls_with_missing_usage == 0

    # If generator calls exist and none reported thoughtsTokenCount, reasoning_tokens is None (unknown).
    if reas_vals:
        total_reasoning: int | None = sum(reas_vals)
    elif total_generator_calls > 0:
        total_reasoning = None
    else:
        total_reasoning = 0

    total_tool_use_prompt_tokens: int | None = sum(tool_vals) if tool_vals else None
    total_cached_content_tokens: int | None = sum(cached_vals) if cached_vals else None

    input_by_modality: dict[str, int] = {}
    output_by_modality: dict[str, int] = {}
    for r in query_records:
        _merge_modality_maps(input_by_modality, r.get("prompt_tokens_details"))
        _merge_modality_maps(output_by_modality, r.get("candidates_tokens_details"))

    total_gemini_output: int | None = (
        (total_output + total_reasoning) if total_reasoning is not None else None
    )

    # C. Combined RAG usage (only sum when BOTH components are completely available!)
    total_rag_tokens: int | None = (
        (total_embedding_tokens + total_generator_tokens)
        if (
            total_embedding_tokens is not None
            and embedding_metadata_complete
            and generator_metadata_complete
        )
        else None
    )
    combined_input_tokens: int | None = (
        (total_embedding_tokens + total_prompt)
        if (
            total_embedding_tokens is not None
            and embedding_metadata_complete
            and gen_calls_with_missing_usage == 0
        )
        else None
    )

    # Exact Averages using distinct_queries as denominator (2-decimal precision: 695/4=173.75, 705/4=176.25)
    avg_embedding_tokens_per_query: float | None = (
        round(total_embedding_tokens / distinct_queries, 2)
        if (distinct_queries > 0 and total_embedding_tokens is not None)
        else None
    )
    avg_generator_tokens_per_query: float | None = (
        round(total_generator_tokens / distinct_queries, 2)
        if (distinct_queries > 0 and generator_metadata_complete)
        else None
    )
    avg_total_rag_tokens_per_query: float | None = (
        round(total_rag_tokens / distinct_queries, 2)
        if (distinct_queries > 0 and total_rag_tokens is not None)
        else None
    )

    llm_run_count = sum(1 for r in query_records if (r.get("total_tokens") or 0) > 0)
    avg_tokens_per_llm_run: float | None = (
        round(total_rag_tokens / llm_run_count, 2)
        if (llm_run_count > 0 and total_rag_tokens is not None)
        else None
    )

    # Generator Token Reconciliation (kept separate from Embedding!)
    matched_count = 0
    mismatched_count = 0
    incomplete_count = 0
    recon_api_total = 0
    recon_local_total = 0
    recon_has_complete = False
    recon_requests: list[dict[str, Any]] = []

    for r in query_records:
        has_gen = int(r.get("llm_calls", 0)) > 0 or (r.get("total_tokens") or 0) > 0
        if not has_gen:
            continue
        rec_recon = r.get("reconciliation") or reconcile_generator_tokens(
            prompt_tokens=r.get("prompt_tokens"),
            visible_output_tokens=r.get("output_tokens"),
            reasoning_tokens=r.get("reasoning_tokens"),
            api_reported_total=r.get("total_tokens"),
            tool_use_prompt_tokens=r.get("tool_use_prompt_tokens"),
        )
        status_val = rec_recon.get("status", "incomplete_metadata")
        if status_val == "matched":
            matched_count += 1
            recon_api_total += int(rec_recon["api_reported_total"])
            recon_local_total += int(rec_recon["locally_calculated_total"])
            recon_has_complete = True
        elif status_val == "mismatched":
            mismatched_count += 1
            recon_api_total += int(rec_recon["api_reported_total"])
            recon_local_total += int(rec_recon["locally_calculated_total"])
            recon_has_complete = True
        else:
            incomplete_count += 1
        recon_requests.append(
            {
                "request_id": r.get("request_id") or r.get("run_id"),
                "model": r.get("model_used") or default_llm_model,
                **rec_recon,
            }
        )

    if matched_count == 0 and mismatched_count == 0 and incomplete_count == 0:
        recon_status = "not_applicable"
        recon_diff: int | None = None
        recon_local_agg: int | None = None
        recon_api_agg: int | None = None
    elif incomplete_count > 0:
        recon_status = "incomplete_metadata"
        recon_api_agg = total_generator_tokens if gen_total_vals else None
        recon_local_agg = None
        recon_diff = None
    elif mismatched_count > 0:
        recon_status = "mismatched"
        recon_api_agg = recon_api_total
        recon_local_agg = recon_local_total
        recon_diff = recon_api_total - recon_local_total
    else:
        recon_status = "matched"
        recon_api_agg = recon_api_total
        recon_local_agg = recon_local_total
        recon_diff = 0 if recon_has_complete else None

    reconciliation_summary = {
        "status": recon_status,
        "matched_count": matched_count,
        "mismatched_count": mismatched_count,
        "incomplete_count": incomplete_count,
        "api_reported_total": recon_api_agg,
        "locally_calculated_total": recon_local_agg,
        "difference": recon_diff,
        "requests": recon_requests[:25],
    }

    # Authoritative Cost Calculation (separated by Embedding, Non-Cached Input, Cached Input, Output+Reasoning)
    custom_pricing_override = (
        input_cost_per_1m is not None
        or output_cost_per_1m is not None
        or cached_input_cost_per_1m is not None
        or embed_cost_per_1m is not None
    )
    emb_cost_total: float | None = 0.0
    non_cached_in_cost_total: float | None = 0.0
    cached_in_cost_total: float | None = 0.0
    gen_in_cost_total: float | None = 0.0
    gen_out_cost_total: float | None = 0.0
    paid_emb_cost_total: float | None = 0.0
    paid_non_cached_in_cost_total: float | None = 0.0
    paid_cached_in_cost_total: float | None = 0.0
    paid_gen_in_cost_total: float | None = 0.0
    paid_gen_out_cost_total: float | None = 0.0
    emb_calls_priced = 0
    gen_calls_priced = 0
    cost_statuses: set[str] = set()
    effective_dates: set[str] = set()

    def _accumulate_emb_cost(ec_info: dict[str, Any]) -> None:
        nonlocal emb_cost_total, paid_emb_cost_total, emb_calls_priced
        emb_calls_priced += 1
        cost_statuses.add(str(ec_info["cost_status"]))
        if ec_info.get("effective_date"):
            effective_dates.add(str(ec_info["effective_date"]))
        if ec_info["total_cost_usd"] is None:
            emb_cost_total = None
        elif emb_cost_total is not None:
            emb_cost_total = round(emb_cost_total + float(ec_info["total_cost_usd"]), 8)
        if ec_info.get("paid_tier_estimated_cost_usd") is None:
            paid_emb_cost_total = None
        elif paid_emb_cost_total is not None:
            paid_emb_cost_total = round(
                paid_emb_cost_total + float(ec_info["paid_tier_estimated_cost_usd"]), 8
            )

    def _accumulate_gen_cost(gc_info: dict[str, Any]) -> None:
        nonlocal non_cached_in_cost_total, cached_in_cost_total, gen_in_cost_total, gen_out_cost_total
        nonlocal paid_non_cached_in_cost_total, paid_cached_in_cost_total
        nonlocal paid_gen_in_cost_total, paid_gen_out_cost_total, gen_calls_priced
        gen_calls_priced += 1
        cost_statuses.add(str(gc_info["cost_status"]))
        if gc_info.get("effective_date"):
            effective_dates.add(str(gc_info["effective_date"]))
        if gc_info["cost_status"] in {"pricing_unavailable", "incomplete_metadata"} or gc_info["total_cost_usd"] is None:
            non_cached_in_cost_total = None
            cached_in_cost_total = None
            gen_in_cost_total = None
            gen_out_cost_total = None
        else:
            if non_cached_in_cost_total is not None:
                non_cached_in_cost_total = round(
                    non_cached_in_cost_total + float(gc_info["non_cached_input_cost_usd"]), 8
                )
            if cached_in_cost_total is not None:
                cached_in_cost_total = round(
                    cached_in_cost_total + float(gc_info["cached_input_cost_usd"]), 8
                )
            if gen_in_cost_total is not None:
                gen_in_cost_total = round(
                    gen_in_cost_total + float(gc_info["generator_input_cost_usd"]), 8
                )
            if gen_out_cost_total is not None:
                gen_out_cost_total = round(
                    gen_out_cost_total + float(gc_info["generator_output_cost_usd"]), 8
                )

        if (
            gc_info["cost_status"] in {"pricing_unavailable", "incomplete_metadata"}
            or gc_info.get("paid_tier_estimated_cost_usd") is None
        ):
            paid_non_cached_in_cost_total = None
            paid_cached_in_cost_total = None
            paid_gen_in_cost_total = None
            paid_gen_out_cost_total = None
        else:
            if paid_non_cached_in_cost_total is not None and gc_info.get("paid_tier_non_cached_input_cost_usd") is not None:
                paid_non_cached_in_cost_total = round(
                    paid_non_cached_in_cost_total + float(gc_info["paid_tier_non_cached_input_cost_usd"]),
                    8,
                )
            if paid_cached_in_cost_total is not None and gc_info.get("paid_tier_cached_input_cost_usd") is not None:
                paid_cached_in_cost_total = round(
                    paid_cached_in_cost_total + float(gc_info["paid_tier_cached_input_cost_usd"]),
                    8,
                )
            if paid_gen_in_cost_total is not None and gc_info.get("paid_tier_generator_input_cost_usd") is not None:
                paid_gen_in_cost_total = round(
                    paid_gen_in_cost_total + float(gc_info["paid_tier_generator_input_cost_usd"]),
                    8,
                )
            if paid_gen_out_cost_total is not None and gc_info.get("paid_tier_generator_output_cost_usd") is not None:
                paid_gen_out_cost_total = round(
                    paid_gen_out_cost_total + float(gc_info["paid_tier_generator_output_cost_usd"]),
                    8,
                )

    if custom_pricing_override:
        eff_in = float(input_cost_per_1m if input_cost_per_1m is not None else 0.0)
        eff_out = float(output_cost_per_1m if output_cost_per_1m is not None else 0.0)
        eff_emb = float(embed_cost_per_1m if embed_cost_per_1m is not None else eff_in)
        cached_sum = total_cached_content_tokens or 0
        non_cached_sum = max(0, total_prompt - cached_sum)
        non_cached_in_cost_total = round((non_cached_sum / 1_000_000.0) * eff_in, 8)
        if cached_input_cost_per_1m is not None:
            cached_in_cost_total = round((cached_sum / 1_000_000.0) * float(cached_input_cost_per_1m), 8)
            gen_in_cost_total = round(non_cached_in_cost_total + cached_in_cost_total, 8)
        else:
            cached_in_cost_total = 0.0
            gen_in_cost_total = round((total_prompt / 1_000_000.0) * eff_in, 8)
        emb_cost_total = round(((total_embedding_tokens or 0) / 1_000_000.0) * eff_emb, 8)
        gen_out_cost_total = round(
            ((total_output + (total_reasoning or 0)) / 1_000_000.0) * eff_out,
            8,
        )
        paid_emb_cost_total = emb_cost_total
        paid_non_cached_in_cost_total = non_cached_in_cost_total
        paid_cached_in_cost_total = cached_in_cost_total
        paid_gen_in_cost_total = gen_in_cost_total
        paid_gen_out_cost_total = gen_out_cost_total
        if gen_calls_with_missing_usage > 0 or gen_calls_with_missing_reasoning > 0 or emb_missing_count > 0:
            cost_statuses.add("incomplete_metadata")
        else:
            cost_statuses.add("complete")
    else:
        for r in query_records:
            raw_api_recs = r.get("api_usage_records") or []
            if isinstance(raw_api_recs, list) and raw_api_recs:
                for attempt_rec in deduplicate_api_usage_records(
                    [dict(x) for x in raw_api_recs if isinstance(x, dict)]
                ):
                    ctype = str(attempt_rec.get("api_call_type") or "generator")
                    tok = attempt_rec.get("normalized_tokens") or attempt_rec
                    m_name = str(attempt_rec.get("model") or "")
                    if ctype == "embedding":
                        ec_info = calculate_api_call_cost(
                            model_name=m_name or default_embed_model,
                            api_call_type="embedding",
                            embedding_tokens=_opt_int(tok.get("embedding_tokens")),
                            pricing_tier=active_tier,
                        )
                        _accumulate_emb_cost(ec_info)
                    else:
                        gc_info = calculate_api_call_cost(
                            model_name=m_name or default_llm_model,
                            api_call_type="generator",
                            prompt_tokens=_opt_int(tok.get("prompt_tokens")),
                            visible_output_tokens=_opt_int(tok.get("output_tokens")),
                            reasoning_tokens=_opt_int(tok.get("reasoning_tokens")),
                            cached_content_tokens=_opt_int(tok.get("cached_content_tokens")),
                            tool_use_prompt_tokens=_opt_int(tok.get("tool_use_prompt_tokens")),
                            pricing_tier=active_tier,
                        )
                        _accumulate_gen_cost(gc_info)
                continue

            ec = int(r.get("embedding_calls", 0))
            if ec > 0:
                emb_m = str(r.get("embed_model") or default_embed_model)
                ec_info = calculate_api_call_cost(
                    model_name=emb_m,
                    api_call_type="embedding",
                    embedding_tokens=r.get("embedding_tokens"),
                    pricing_tier=active_tier,
                )
                _accumulate_emb_cost(ec_info)

            has_gen = int(r.get("llm_calls", 0)) > 0 or (r.get("total_tokens") or 0) > 0
            if has_gen:
                gen_m = str(r.get("model_used") or default_llm_model)
                gc_info = calculate_api_call_cost(
                    model_name=gen_m,
                    api_call_type="generator",
                    prompt_tokens=r.get("prompt_tokens"),
                    visible_output_tokens=r.get("output_tokens"),
                    reasoning_tokens=r.get("reasoning_tokens"),
                    cached_content_tokens=r.get("cached_content_tokens"),
                    tool_use_prompt_tokens=r.get("tool_use_prompt_tokens"),
                    pricing_tier=active_tier,
                )
                _accumulate_gen_cost(gc_info)

    if "pricing_unavailable" in cost_statuses:
        cost_status = "pricing_unavailable"
        est_cost: float | None = None
        paid_est_cost: float | None = None
    else:
        components = []
        if emb_calls_priced > 0 or (custom_pricing_override and (total_embedding_tokens or 0) > 0):
            components.append(emb_cost_total)
        if gen_calls_priced > 0 or custom_pricing_override:
            components.extend([gen_in_cost_total, gen_out_cost_total])

        paid_components = []
        if emb_calls_priced > 0 or (custom_pricing_override and (total_embedding_tokens or 0) > 0):
            paid_components.append(paid_emb_cost_total)
        if gen_calls_priced > 0 or custom_pricing_override:
            paid_components.extend([paid_gen_in_cost_total, paid_gen_out_cost_total])

        if not components:
            est_cost = 0.0
            paid_est_cost = 0.0
            cost_status = "complete"
        elif any(c is None for c in components) or "incomplete_metadata" in cost_statuses:
            # Do not turn known partial components (including Free Tier $0) into a misleading total.
            est_cost = None
            paid_est_cost = None
            cost_status = "incomplete_metadata"
        else:
            est_cost = round(sum(float(c) for c in components if c is not None), 6)
            paid_est_cost = round(sum(float(c) for c in paid_components if c is not None), 6)
            cost_status = (
                "partial_missing_reasoning"
                if "partial_missing_reasoning" in cost_statuses
                else (
                    "incomplete_metadata"
                    if "incomplete_metadata" in cost_statuses
                    else "complete"
                )
            )

    cost_per_query: float | None = (
        round(est_cost / distinct_queries, 8)
        if (distinct_queries > 0 and est_cost is not None)
        else None
    )
    cost_per_successful_query: float | None = (
        round(est_cost / successful_requests, 8)
        if (successful_requests > 0 and est_cost is not None)
        else None
    )
    cost_per_1k: float | None = (
        round(cost_per_query * 1000.0, 4)
        if cost_per_query is not None
        else None
    )

    blocked = sum(1 for r in query_records if r.get("blocked"))
    quota_blocked = sum(1 for r in query_records if r.get("quota_blocked"))
    cache_hits = sum(1 for r in query_records if r.get("cache_status") in {"exact", "semantic"})
    best_scores = [float(r["best_score"]) for r in query_records if r.get("best_score") is not None]
    avg_scores = [
        float(r["avg_chunk_score"]) for r in query_records if r.get("avg_chunk_score") is not None
    ]
    retrieval_records = [
        r
        for r in query_records
        if r.get("kept_chunks", 0) > 0 or r.get("raw_chunks", 0) > 0 or r.get("not_found_hit")
    ]
    pruned_count = sum(1 for r in query_records if r.get("context_pruned"))
    not_found_count = sum(1 for r in query_records if r.get("not_found_hit"))

    all_chunk_scores = [
        float(score)
        for record in retrieval_records
        for score in (record.get("raw_chunk_scores") or [])
    ]
    chunk_score_distribution = [
        {"label": "0.90–1.00", "count": sum(1 for score in all_chunk_scores if score >= 0.90)},
        {"label": "0.80–0.89", "count": sum(1 for score in all_chunk_scores if 0.80 <= score < 0.90)},
        {"label": "0.70–0.79", "count": sum(1 for score in all_chunk_scores if 0.70 <= score < 0.80)},
        {"label": "0.62–0.69", "count": sum(1 for score in all_chunk_scores if 0.62 <= score < 0.70)},
        {"label": "Below 0.62", "count": sum(1 for score in all_chunk_scores if score < 0.62)},
    ]

    retrieval_score_buckets = [
        {"label": "0.90–1.00", "count": sum(1 for score in best_scores if score >= 0.90)},
        {"label": "0.80–0.89", "count": sum(1 for score in best_scores if 0.80 <= score < 0.90)},
        {"label": "0.70–0.79", "count": sum(1 for score in best_scores if 0.70 <= score < 0.80)},
        {"label": "0.62–0.69", "count": sum(1 for score in best_scores if 0.62 <= score < 0.70)},
        {"label": "Below 0.62", "count": sum(1 for score in best_scores if score < 0.62)},
    ]

    thumbs_vals = [r["thumbs_score"] for r in query_records if r.get("thumbs_score") is not None]
    faith_vals = [
        r["faithfulness_score"] for r in query_records if r.get("faithfulness_score") is not None
    ]
    rel_vals = [
        r["relevancy_score"] for r in query_records if r.get("relevancy_score") is not None
    ]
    policy_vals = [r["policy_correctness_score"] for r in query_records if r.get("policy_correctness_score") is not None]
    citation_vals = [r["citation_quality_score"] for r in query_records if r.get("citation_quality_score") is not None]
    refusal_vals = [r["safe_refusal_score"] for r in query_records if r.get("safe_refusal_score") is not None]
    throughput_per_hour = round(distinct_queries / max(1, hours), 2)

    return {
        # Request & Call Counters (cleanly separated)
        "total_runs": distinct_queries,
        "total_user_queries": distinct_queries,
        "total_conversations": total_conversations,
        "total_successful_requests": successful_requests,
        "total_failed_requests": failed_requests,
        "llm_runs": llm_run_count,
        "embedding_calls": total_embedding_calls,
        "total_embedding_api_calls": total_embedding_calls,
        "llm_calls": total_generator_calls,
        "total_generator_api_calls": total_generator_calls,
        "total_api_calls": total_api_calls,
        "llm_retries": llm_retries,
        "throughput_per_hour": throughput_per_hour,
        "throughput_per_minute": round(distinct_queries / max(1, hours * 60), 4),

        # Latency
        "latency_min_ms": round(min(latencies), 2) if latencies else None,
        "latency_p50_ms": _percentile(latencies, 50) if latencies else None,
        "latency_p95_ms": _percentile(latencies, 95) if latencies else None,
        "latency_p99_ms": _percentile(latencies, 99) if latencies else None,
        "latency_max_ms": round(max(latencies), 2) if latencies else None,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "success_rate": round(successful_requests / distinct_queries, 4) if distinct_queries else None,
        "retry_rate": round(sum(1 for r in query_records if int(r.get("retry_count", 0)) > 0) / distinct_queries, 4) if distinct_queries else None,
        "timeout_count": sum(count for name, count in error_categories.items() if "timeout" in name.lower()),
        "error_categories": error_categories,
        "stage_latency_summary": stage_latency_summary,
        "avg_model_ttft_ms": round(sum(ttft_values) / len(ttft_values), 2) if ttft_values else None,
        "p95_model_ttft_ms": _percentile(ttft_values, 95) if ttft_values else None,
        "avg_inter_chunk_latency_ms": round(sum(inter_chunk_values) / len(inter_chunk_values), 2) if inter_chunk_values else None,
        "p95_inter_chunk_latency_ms": _percentile(inter_chunk_values, 95) if inter_chunk_values else None,
        "avg_embedding_latency_ms": round(sum(embedding_stage_values) / len(embedding_stage_values), 2) if embedding_stage_values else None,
        "avg_vector_search_latency_ms": round(sum(vector_stage_values) / len(vector_stage_values), 2) if vector_stage_values else None,
        "exact_cache_hits": len(exact_cache_records),
        "semantic_cache_hits": len(semantic_cache_records),
        "avg_cache_hit_latency_ms": round(sum(cache_hit_latencies) / len(cache_hit_latencies), 2) if cache_hit_latencies else None,
        "avg_cache_miss_latency_ms": round(sum(cache_miss_latencies) / len(cache_miss_latencies), 2) if cache_miss_latencies else None,
        "avg_generation_duration_ms": round(sum(generation_values) / len(generation_values), 2) if generation_values else None,
        "streaming_samples": streaming_samples,
        # A. Retrieval / Embedding Tokens
        "embedding_tokens": total_embedding_tokens,
        "embedding_metadata_complete": embedding_metadata_complete,
        "embedding_missing_count": emb_missing_count,
        "avg_embedding_tokens_per_query": avg_embedding_tokens_per_query,

        # B. Generator / LLM Tokens
        "prompt_tokens": total_prompt,
        "output_tokens": total_output,
        "reasoning_tokens": total_reasoning,
        "reasoning_missing_count": gen_calls_with_missing_reasoning,
        "generator_metadata_complete": generator_metadata_complete,
        "generator_missing_count": gen_calls_with_missing_usage,
        "gemini_output_tokens": total_gemini_output,
        "total_tokens": total_generator_tokens,
        "total_generator_tokens": total_generator_tokens,
        "tool_use_prompt_tokens": total_tool_use_prompt_tokens,
        "cached_content_tokens": total_cached_content_tokens,
        "input_tokens_by_modality": input_by_modality or None,
        "output_tokens_by_modality": output_by_modality or None,

        # C. Combined RAG Usage & Exact Averages
        "combined_input_tokens": combined_input_tokens,
        "combined_total_tokens": total_rag_tokens,
        "total_rag_tokens": total_rag_tokens,
        "avg_tokens_per_query": avg_generator_tokens_per_query,
        "avg_generator_tokens_per_query": avg_generator_tokens_per_query,
        "avg_total_rag_tokens_per_query": avg_total_rag_tokens_per_query,
        "avg_tokens_per_llm_run": avg_tokens_per_llm_run,

        # Reconciliation
        "reconciliation": reconciliation_summary,

        # Cost Breakdown (estimated separated from verified billing & Paid counterfactual)
        "pricing_tier": active_tier,
        "pricing_effective_dates": sorted(effective_dates),
        "cost_status": cost_status,
        "embedding_cost_usd": emb_cost_total,
        "non_cached_input_cost_usd": non_cached_in_cost_total,
        "cached_input_cost_usd": cached_in_cost_total,
        "generator_input_cost_usd": gen_in_cost_total,
        "generator_output_cost_usd": gen_out_cost_total,
        "estimated_cost_usd": est_cost,
        "paid_tier_embedding_cost_usd": paid_emb_cost_total,
        "paid_tier_non_cached_input_cost_usd": paid_non_cached_in_cost_total,
        "paid_tier_cached_input_cost_usd": paid_cached_in_cost_total,
        "paid_tier_generator_input_cost_usd": paid_gen_in_cost_total,
        "paid_tier_generator_output_cost_usd": paid_gen_out_cost_total,
        "paid_tier_estimated_cost_usd": paid_est_cost,
        "verified_billing_cost_usd": None,
        "cost_per_1k_queries_usd": cost_per_1k,
        "cost_per_query_usd": cost_per_query,
        # Includes all recorded request spend (including failed attempts) divided by successful answers.
        "cost_per_successful_query_usd": cost_per_successful_query,

        # Safety & RAG quality fields (used by sibling dashboard modules)
        "error_count": failed_requests,
        "error_rate": round(failed_requests / distinct_queries, 4) if distinct_queries else 0.0,
        "guardrail_block_count": blocked,
        "guardrail_block_rate": round(blocked / distinct_queries, 4) if distinct_queries else 0.0,
        "quota_blocked_count": quota_blocked,
        "cache_hits": cache_hits,
        "cache_hit_rate": round(cache_hits / distinct_queries, 4) if distinct_queries else 0.0,
        "avg_best_score": round(sum(best_scores) / len(best_scores), 4) if best_scores else None,
        "avg_similarity_score": round(sum(avg_scores) / len(avg_scores), 4) if avg_scores else None,
        "retrieval_score_distribution": retrieval_score_buckets,
        "chunk_score_distribution": chunk_score_distribution,
        "chunk_score_sample_count": len(all_chunk_scores),
        "retrieval_query_count": len(retrieval_records),
        "retrieval_not_found_count": not_found_count,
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
        "not_found_rate": round(not_found_count / distinct_queries, 4) if distinct_queries else 0.0,
        "thumbs_count": len(thumbs_vals),
        "thumbs_up_rate": round(sum(thumbs_vals) / len(thumbs_vals), 4) if thumbs_vals else None,
        "avg_faithfulness": round(sum(faith_vals) / len(faith_vals), 4) if faith_vals else None,
        "avg_answer_relevancy": round(sum(rel_vals) / len(rel_vals), 4) if rel_vals else None,
        "avg_policy_correctness": round(sum(policy_vals) / len(policy_vals), 4) if policy_vals else None,
        "avg_citation_quality": round(sum(citation_vals) / len(citation_vals), 4) if citation_vals else None,
        "avg_safe_refusal": round(sum(refusal_vals) / len(refusal_vals), 4) if refusal_vals else None,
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


def classify_budget_outlook(
    *,
    daily_limit_usd: float | None,
    monthly_limit_usd: float | None,
    today_requests: int,
    today_cost_complete: bool,
    daily_utilization: float | None,
    month_to_date_cost_complete: bool,
    month_to_date_utilization: float | None,
    monthly_utilization: float | None,
) -> str:
    """Classify budget status without treating missing telemetry as zero spend."""
    if daily_limit_usd is None and monthly_limit_usd is None:
        return "not_configured"
    if (
        (daily_limit_usd is not None and today_requests > 0 and not today_cost_complete)
        or (monthly_limit_usd is not None and not month_to_date_cost_complete)
    ):
        return "insufficient_data"
    values = (daily_utilization, month_to_date_utilization, monthly_utilization)
    if any(value is not None and value >= 1.0 for value in values):
        return "over_budget"
    if any(value is not None and value >= 0.8 for value in values):
        return "near_limit"
    return "within_limit"


async def fetch_analytics_snapshot(
    *,
    settings: Settings | None = None,
    hours: int = 168,
    limit: int = 100,
    bypass_cache: bool = False,
    direct_gemini_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch live telemetry from LangSmith + optional direct Gemini records, deduplicated cleanly."""
    cfg = settings or get_settings()
    cache_key = (cfg.langsmith_project, hours)
    now = time.monotonic()

    if not bypass_cache and direct_gemini_records is None and cache_key in _METRICS_CACHE:
        cached_at, cached_payload = _METRICS_CACHE[cache_key]
        if now - cached_at < _CACHE_TTL_SECONDS:
            return cached_payload

    client = get_langsmith_client(cfg)
    langsmith_connected = client is not None and bool(cfg.langsmith_api_key)
    langsmith_project_url = ""
    raw_runs: list[Any] = []
    langsmith_error: str | None = None

    if client is not None:
        try:
            proj = await client.aread_project(project_name=cfg.langsmith_project)
            langsmith_project_url = str(getattr(proj, "url", "") or "")
            project_id = str(getattr(proj, "id", "") or "")
            if not project_id:
                raise RuntimeError("LangSmith project ID could not be resolved")

            start_time = datetime.now(UTC) - timedelta(hours=hours)
            async for run in client.runs.query(
                project_ids=[project_id],
                is_root=True,
                min_start_time=start_time,
                page_size=min(max(limit, 1), 1000),
                selects=[
                    "ID", "START_TIME", "END_TIME", "ERROR", "EXTRA", "METADATA",
                    "FEEDBACK_STATS", "OUTPUTS", "TAGS", "PROMPT_TOKENS",
                    "COMPLETION_TOKENS", "TOTAL_TOKENS",
                ],
            ):
                raw_runs.append(run)
                if len(raw_runs) >= limit:
                    break
        except Exception as exc:  # noqa: BLE001 - return graceful empty telemetry on API fault
            langsmith_error = type(exc).__name__

    persisted_records = fetch_persisted_api_usage_records(hours=hours, settings=cfg)
    direct_records = list(direct_gemini_records or []) + persisted_records
    records = merge_and_deduplicate_runs(raw_runs, direct_records or None, settings=cfg)
    active_tier = normalize_pricing_tier(cfg.gemini_pricing_tier)

    overall = summarize_normalized_runs(
        records,
        hours=hours,
        pricing_tier=active_tier,
        input_cost_per_1m=cfg.gemini_input_cost_per_1m,
        output_cost_per_1m=cfg.gemini_output_cost_per_1m,
        cached_input_cost_per_1m=cfg.gemini_cached_input_cost_per_1m,
        embed_cost_per_1m=cfg.gemini_embed_cost_per_1m,
        default_llm_model=cfg.gemini_model or "gemini-2.5-flash",
        default_embed_model=cfg.gemini_embed_model or "gemini-embedding-001",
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

        tok = rec.get("total_tokens") or 0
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
                hours=hours,
                pricing_tier=active_tier,
                input_cost_per_1m=cfg.gemini_input_cost_per_1m,
                output_cost_per_1m=cfg.gemini_output_cost_per_1m,
                cached_input_cost_per_1m=cfg.gemini_cached_input_cost_per_1m,
                embed_cost_per_1m=cfg.gemini_embed_cost_per_1m,
                default_llm_model=cfg.gemini_model or "gemini-2.5-flash",
                default_embed_model=cfg.gemini_embed_model or "gemini-embedding-001",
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
            hours=hours,
            pricing_tier=active_tier,
            input_cost_per_1m=cfg.gemini_input_cost_per_1m,
            output_cost_per_1m=cfg.gemini_output_cost_per_1m,
            cached_input_cost_per_1m=cfg.gemini_cached_input_cost_per_1m,
            embed_cost_per_1m=cfg.gemini_embed_cost_per_1m,
            default_llm_model=cfg.gemini_model or "gemini-2.5-flash",
            default_embed_model=cfg.gemini_embed_model or "gemini-embedding-001",
        )

    # Daily aggregates from deduplicated user requests (not individual provider attempts).
    daily_usage_map: dict[str, dict[str, Any]] = {}
    for rec in records:
        raw_ts = str(rec.get("timestamp") or "")
        if not raw_ts:
            continue
        try:
            day = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        emb_calls = int(rec.get("embedding_calls") or 0)
        gen_calls = int(rec.get("llm_calls") or 0)
        emb_cost_info = rec.get("emb_cost_info") or {}
        gen_cost_info = rec.get("gen_cost_info") or {}
        bucket = daily_usage_map.setdefault(day, {
            "date": day, "input_tokens": 0, "output_tokens": 0,
            "embedding_tokens": 0, "generator_tokens": 0,
            "total_rag_tokens": 0, "estimated_cost_usd": 0.0,
            "embedding_cost_usd": 0.0, "generator_cost_usd": 0.0,
            "cost_complete": True, "requests": 0,
        })
        bucket["requests"] += 1
        bucket["input_tokens"] += int(rec.get("prompt_tokens") or 0)
        bucket["output_tokens"] += int(rec.get("output_tokens") or 0)
        emb = rec.get("embedding_tokens")
        gen = rec.get("total_tokens")
        if emb is None and emb_calls > 0:
            bucket["cost_complete"] = False
        else:
            bucket["embedding_tokens"] += int(emb or 0)
        if gen is None and gen_calls > 0:
            bucket["cost_complete"] = False
        else:
            bucket["generator_tokens"] += int(gen or 0)
        if (emb is not None or emb_calls == 0) and (gen is not None or gen_calls == 0):
            bucket["total_rag_tokens"] += int(emb or 0) + int(gen or 0)
        emb_cost = emb_cost_info.get("total_cost_usd", 0.0 if emb_calls == 0 else None)
        gen_cost = gen_cost_info.get("total_cost_usd", 0.0 if gen_calls == 0 else None)
        if emb_cost is None or gen_cost is None:
            bucket["cost_complete"] = False
        else:
            bucket["embedding_cost_usd"] = round(bucket["embedding_cost_usd"] + float(emb_cost), 8)
            bucket["generator_cost_usd"] = round(bucket["generator_cost_usd"] + float(gen_cost), 8)
            bucket["estimated_cost_usd"] = round(bucket["estimated_cost_usd"] + float(emb_cost) + float(gen_cost), 8)
    daily_performance_map: dict[str, dict[str, Any]] = {}
    for rec in records:
        raw_ts = str(rec.get("timestamp") or "")
        if not raw_ts:
            continue
        try:
            day = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).date().isoformat()
        except ValueError:
            continue
        bucket = daily_performance_map.setdefault(day, {
            "date": day, "requests": 0, "successful_requests": 0,
            "failed_requests": 0, "latency_values": [],
            "cache_hits": 0, "retries": 0,
        })
        bucket["requests"] += 1
        bucket["successful_requests"] += int(not rec.get("error"))
        bucket["failed_requests"] += int(bool(rec.get("error")))
        if float(rec.get("latency_ms") or 0) > 0:
            bucket["latency_values"].append(float(rec["latency_ms"]))
        bucket["cache_hits"] += int(rec.get("cache_status") in {"exact", "semantic"})
        bucket["retries"] += int(rec.get("retry_count", rec.get("llm_retries", 0)) or 0)
    daily_performance = []
    for day in sorted(daily_performance_map):
        bucket = daily_performance_map[day]
        vals = bucket.pop("latency_values")
        daily_performance.append({
            **bucket,
            "avg_latency_ms": round(sum(vals) / len(vals), 2) if vals else None,
            "p95_latency_ms": _percentile(vals, 95) if vals else None,
            "cache_hit_rate": round(bucket["cache_hits"] / bucket["requests"], 4) if bucket["requests"] else None,
        })

    daily_usage = [daily_usage_map[k] for k in sorted(daily_usage_map)]
    today = datetime.now(UTC).date().isoformat()
    today_usage = next((d for d in daily_usage if d["date"] == today), None)
    observed_cost_days = [d for d in daily_usage if d["cost_complete"]]
    avg_daily_cost = (
        sum(d["estimated_cost_usd"] for d in observed_cost_days) / len(observed_cost_days)
        if observed_cost_days else None
    )
    days_in_month = calendar.monthrange(datetime.now(UTC).year, datetime.now(UTC).month)[1]
    month_projection = round((avg_daily_cost or 0.0) * days_in_month, 8) if avg_daily_cost is not None else None
    split_day = (datetime.now(UTC).date() - timedelta(days=max(1, hours // 48))).isoformat()
    current_period_days = [d for d in observed_cost_days if d["date"] >= split_day]
    previous_period_days = [d for d in observed_cost_days if d["date"] < split_day]
    current_period_cost = sum(d["estimated_cost_usd"] for d in current_period_days)
    previous_period_cost = sum(d["estimated_cost_usd"] for d in previous_period_days)
    period_comparison = {
        "current_period_cost_usd": round(current_period_cost, 8),
        "previous_period_cost_usd": round(previous_period_cost, 8),
        "change_percent": round((current_period_cost - previous_period_cost) / previous_period_cost * 100, 2) if previous_period_cost > 0 else None,
        "current_days": len(current_period_days), "previous_days": len(previous_period_days),
    }
    daily_budget = cfg.daily_cost_budget_usd
    monthly_budget = cfg.monthly_cost_budget_usd
    daily_spend = today_usage["estimated_cost_usd"] if today_usage and today_usage["cost_complete"] else None
    current_month = datetime.now(UTC).date().strftime("%Y-%m")
    month_to_date_days = [d for d in daily_usage if d["date"].startswith(current_month)]
    month_start = datetime.now(UTC).date().replace(day=1)
    month_window_is_complete = hours >= (datetime.now(UTC).date() - month_start).days * 24 + 24
    month_to_date_complete = month_window_is_complete and bool(month_to_date_days) and all(d["cost_complete"] for d in month_to_date_days)
    month_to_date_spend = (
        round(sum(d["estimated_cost_usd"] for d in month_to_date_days), 8)
        if month_to_date_complete else None
    )
    outlook_status = classify_budget_outlook(
        daily_limit_usd=daily_budget,
        monthly_limit_usd=monthly_budget,
        today_requests=int(today_usage["requests"]) if today_usage else 0,
        today_cost_complete=bool(today_usage and today_usage["cost_complete"]),
        daily_utilization=round(daily_spend / daily_budget, 4) if daily_spend is not None and daily_budget and daily_budget > 0 else None,
        month_to_date_cost_complete=month_to_date_complete,
        month_to_date_utilization=round(month_to_date_spend / monthly_budget, 4) if month_to_date_spend is not None and monthly_budget and monthly_budget > 0 else None,
        monthly_utilization=round(month_projection / monthly_budget, 4) if month_projection is not None and monthly_budget and monthly_budget > 0 else None,
    )
    budget_status = {
        "outlook_status": outlook_status,
        "daily_limit_usd": daily_budget, "monthly_limit_usd": monthly_budget,
        "today_spend_usd": daily_spend,
        "today_cost_complete": bool(today_usage and today_usage["cost_complete"]),
        "today_requests": int(today_usage["requests"]) if today_usage else 0,
        "daily_utilization": round(daily_spend / daily_budget, 4) if daily_spend is not None and daily_budget and daily_budget > 0 else None,
        "month_to_date_spend_usd": month_to_date_spend,
        "month_to_date_cost_complete": month_to_date_complete,
        "month_to_date_utilization": round(month_to_date_spend / monthly_budget, 4) if month_to_date_spend is not None and monthly_budget and monthly_budget > 0 else None,
        "projected_monthly_usd": month_projection,
        "monthly_utilization": round(month_projection / monthly_budget, 4) if month_projection is not None and monthly_budget and monthly_budget > 0 else None,
        "warning": bool((daily_spend is not None and daily_budget and daily_spend >= daily_budget * 0.8) or (month_to_date_spend is not None and monthly_budget and month_to_date_spend >= monthly_budget * 0.8) or (month_projection is not None and monthly_budget and month_projection >= monthly_budget * 0.8)),
        "projection_basis_days": len(observed_cost_days),
        "period_comparison": period_comparison,
    }

    recent_runs = [
        {
            "run_id": r["run_id"],
            "request_id": r["request_id"],
            "estimated_cost_usd": (
                round(float((r.get("emb_cost_info") or {}).get("total_cost_usd") or 0.0)
                + float((r.get("gen_cost_info") or {}).get("total_cost_usd") or 0.0), 8)
                if (r.get("emb_cost_info") or {}).get("total_cost_usd") is not None
                and (r.get("gen_cost_info") or {}).get("total_cost_usd") is not None else None
            ),
            "cost_status": "complete" if (r.get("gen_cost_info") or {}).get("cost_status", "complete") == "complete" and (r.get("emb_cost_info") or {}).get("cost_status", "complete") == "complete" else "incomplete",
            "pricing_tier": (r.get("gen_cost_info") or {}).get("pricing_tier") or (r.get("emb_cost_info") or {}).get("pricing_tier") or active_tier,
            "conversation_id": r["conversation_id"],
            "run_url": r["run_url"],
            "user_hash": r["user_hash"],
            "timestamp": r["timestamp"],
            "latency_ms": r["latency_ms"],
            "best_score": r.get("best_score"),
            "avg_chunk_score": r.get("avg_chunk_score"),
            "raw_chunks": r.get("raw_chunks"),
            "kept_chunks": r.get("kept_chunks"),
            "context_pruned": r.get("context_pruned", False),
            "not_found_hit": r.get("not_found_hit", False),
            "blocked_reason": r.get("blocked_reason"),
            "stage_timings_ms": r.get("stage_timings_ms") or {},
            "embedding_latency_ms": r.get("embedding_latency_ms"),
            "vector_search_latency_ms": r.get("vector_search_latency_ms"),
            "generation_duration_ms": r.get("generation_duration_ms"),
            "model_ttft_ms": r.get("model_ttft_ms"),
            "inter_chunk_avg_ms": r.get("inter_chunk_avg_ms"),
            "inter_chunk_p95_ms": r.get("inter_chunk_p95_ms"),
            "streaming_metadata_available": r.get("streaming_metadata_available"),
            "error_type": r.get("error_type"),
            "retry_count": r.get("retry_count", r.get("llm_retries", 0)),
            "embedding_tokens": r["embedding_tokens"],
            "prompt_tokens": r["prompt_tokens"],
            "combined_input_tokens": r["combined_input_tokens"],
            "output_tokens": r["output_tokens"],
            "reasoning_tokens": r["reasoning_tokens"],
            "gemini_output_tokens": r["gemini_output_tokens"],
            "total_tokens": r["total_tokens"],
            "combined_total_tokens": r["combined_total_tokens"],
            "reconciliation_status": r["reconciliation"]["status"],
            "embedding_calls": r["embedding_calls"],
            "llm_calls": r["llm_calls"],
            "cache_status": r["cache_status"],
            "model_used": r["model_used"],
            "flags": r["flags"],
            "tags": r["tags"],
            "error": r["error"],
            "thumbs_score": r["thumbs_score"],
            "faithfulness_score": r.get("faithfulness_score"),
            "relevancy_score": r.get("relevancy_score"),
            "policy_correctness_score": r.get("policy_correctness_score"),
            "citation_quality_score": r.get("citation_quality_score"),
            "safe_refusal_score": r.get("safe_refusal_score"),
        }
        for r in records[:100]
    ]

    retrieval_records_for_payload = [
        r for r in records
        if r.get("kept_chunks", 0) > 0
        or r.get("raw_chunks", 0) > 0
        or r.get("not_found_hit")
    ]
    retrieval_runs = [
        {
            "run_id": r["run_id"],
            "request_id": r["request_id"],
            "run_url": r["run_url"],
            "timestamp": r["timestamp"],
            "latency_ms": r["latency_ms"],
            "best_score": r.get("best_score"),
            "avg_chunk_score": r.get("avg_chunk_score"),
            "raw_chunks": r.get("raw_chunks"),
            "kept_chunks": r.get("kept_chunks"),
            "raw_chunk_scores": r.get("raw_chunk_scores") or [],
            "kept_chunk_scores": r.get("kept_chunk_scores") or [],
            "context_pruned": r.get("context_pruned", False),
            "not_found_hit": r.get("not_found_hit", False),
            "blocked_reason": r.get("blocked_reason"),
            "error": r.get("error", False),
            "error_type": r.get("error_type"),
            "stage_timings_ms": r.get("stage_timings_ms") or {},
            "embedding_latency_ms": r.get("embedding_latency_ms"),
            "vector_search_latency_ms": r.get("vector_search_latency_ms"),
            "generation_duration_ms": r.get("generation_duration_ms"),
            "cache_status": r.get("cache_status"),
        }
        for r in retrieval_records_for_payload[:100]
    ]

    model_buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        if rec["llm_calls"] > 0 or (rec.get("total_tokens") or 0) > 0:
            m_name = rec["model_used"] or cfg.gemini_model or "gemini-2.5-flash"
            model_buckets.setdefault(m_name, []).append(rec)

    emb_model_name = cfg.gemini_embed_model or "gemini-embedding-001"
    llm_model_name = cfg.gemini_model or "gemini-2.5-flash"
    emb_pricing = get_model_pricing(emb_model_name, pricing_tier=active_tier)
    llm_pricing = get_model_pricing(llm_model_name, pricing_tier=active_tier)
    model_breakdown: list[dict[str, Any]] = [
        {
            "model": emb_model_name,
            "role": "Retrieval (Embedding)",
            "pricing_tier": emb_pricing.pricing_tier if emb_pricing else None,
            "pricing_available": emb_pricing is not None,
            "calls": overall["embedding_calls"],
            "input_tokens": overall["embedding_tokens"],
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "cached_content_tokens": None,
            "total_tokens": overall["embedding_tokens"],
            "estimated_cost_usd": overall["embedding_cost_usd"],
            "paid_tier_estimated_cost_usd": overall["paid_tier_embedding_cost_usd"],
        }
    ]
    for m_name, m_recs in sorted(model_buckets.items(), key=lambda kv: len(kv[1]), reverse=True):
        m_summary = summarize_normalized_runs(
            m_recs,
            hours=hours,
            pricing_tier=active_tier,
            input_cost_per_1m=cfg.gemini_input_cost_per_1m,
            output_cost_per_1m=cfg.gemini_output_cost_per_1m,
            cached_input_cost_per_1m=cfg.gemini_cached_input_cost_per_1m,
            embed_cost_per_1m=cfg.gemini_embed_cost_per_1m,
            default_llm_model=m_name,
            default_embed_model=emb_model_name,
        )
        m_pricing = get_model_pricing(m_name, pricing_tier=active_tier)
        model_breakdown.append(
            {
                "model": m_name,
                "role": "Generator (LLM)",
                "pricing_tier": m_pricing.pricing_tier if m_pricing else None,
                "pricing_available": m_pricing is not None,
                "calls": m_summary["total_generator_api_calls"],
                "input_tokens": m_summary["prompt_tokens"],
                "output_tokens": m_summary["output_tokens"],
                "reasoning_tokens": m_summary["reasoning_tokens"],
                "cached_content_tokens": m_summary["cached_content_tokens"],
                "total_tokens": m_summary["total_generator_tokens"],
                "estimated_cost_usd": (
                    round(
                        (m_summary["generator_input_cost_usd"] or 0.0)
                        + (m_summary["generator_output_cost_usd"] or 0.0),
                        6,
                    )
                    if (
                        m_summary["generator_input_cost_usd"] is not None
                        and m_summary["generator_output_cost_usd"] is not None
                    )
                    else None
                ),
                "paid_tier_estimated_cost_usd": (
                    round(
                        (m_summary["paid_tier_generator_input_cost_usd"] or 0.0)
                        + (m_summary["paid_tier_generator_output_cost_usd"] or 0.0),
                        6,
                    )
                    if (
                        m_summary["paid_tier_generator_input_cost_usd"] is not None
                        and m_summary["paid_tier_generator_output_cost_usd"] is not None
                    )
                    else None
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
        "pricing_tier": active_tier,
        "pricing_per_1m_usd": {
            "tier": active_tier,
            "input": (
                cfg.gemini_input_cost_per_1m
                if cfg.gemini_input_cost_per_1m is not None
                else (llm_pricing.input_price_per_1m if llm_pricing else None)
            ),
            "output": (
                cfg.gemini_output_cost_per_1m
                if cfg.gemini_output_cost_per_1m is not None
                else (llm_pricing.output_price_per_1m if llm_pricing else None)
            ),
            "cached_input": (
                cfg.gemini_cached_input_cost_per_1m
                if cfg.gemini_cached_input_cost_per_1m is not None
                else (llm_pricing.cached_input_price_per_1m if llm_pricing else None)
            ),
            "embedding": (
                cfg.gemini_embed_cost_per_1m
                if cfg.gemini_embed_cost_per_1m is not None
                else (emb_pricing.input_price_per_1m if emb_pricing else None)
            ),
        },
        "pricing_catalog": {k: v.to_dict() for k, v in MODEL_PRICING_CATALOG.items()},
        "active_pricing_catalog": {
            k: v.to_dict() for k, v in get_pricing_catalog(active_tier).items()
        },
        "governance": {
            "daily_token_quota": cfg.daily_token_quota,
            "rate_limit_per_minute": cfg.rate_limit_per_minute,
            "pricing_tier": active_tier,
            "top_k": cfg.top_k,
            "max_context_chunks": cfg.max_context_chunks,
            "similarity_threshold": cfg.similarity_threshold,
            "embed_model": emb_model_name,
            "llm_model": llm_model_name,
            "fast_model": cfg.gemini_fast_model,
            "pinecone_namespace": cfg.pinecone_namespace,
            "pinecone_index_host": urlsplit(cfg.pinecone_index_host.strip()).hostname
                if cfg.pinecone_index_host.strip() else None,
            "pinecone_index_configured": bool(
                cfg.pinecone_api_key.strip() and cfg.pinecone_index_host.strip()
            ),
            "semantic_cache_enabled": cfg.enable_semantic_cache,
            "semantic_cache_threshold": cfg.semantic_cache_threshold,
            "context_score_gap": cfg.context_score_gap,
            "max_context_chars": cfg.max_context_chars,
        },
        "live_summary": overall,
        "latency_distribution": lat_buckets,
        "token_distribution": tok_buckets,
        "model_breakdown": model_breakdown,
        "user_breakdown": user_breakdown,
        "daily_usage": daily_usage,
        "daily_performance": daily_performance,
        "budget": budget_status,
        "experiments": experiments,
        "recent_runs": recent_runs,
        "retrieval_runs": retrieval_runs,
        "benchmarks": load_saved_benchmarks(),
    }
    if direct_gemini_records is None:
        _METRICS_CACHE[cache_key] = (now, payload)
    return payload
