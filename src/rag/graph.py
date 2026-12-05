"""Stateless LangGraph RAG pipeline with semantic caching, token pruning, guardrails, and LangSmith."""

from __future__ import annotations

import contextvars
import time
import uuid
from datetime import UTC, datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree, tracing_context

from src.rag.cache import TwoTierSemanticCache
from src.rag.config import Settings, get_settings
from src.rag.guardrails import (
    redact_pii,
    run_input_guardrails,
    run_output_guardrails,
    sanitize_history,
)
from src.rag.llm import (
    NOT_FOUND_MESSAGE,
    LLMGenerationError,
    _aggregate_attempt_usage,
    generate_policy_answer,
)
from src.rag.logging_utils import (
    configure_langsmith_env,
    flush_langsmith,
    get_langsmith_client,
    sanitize_langsmith_payload,
)
from src.rag.models import ChatResponse, ChatTurn, RetrievedChunk, SourceCitation
from src.rag.pricing import calculate_api_call_cost
from src.rag.retriever import (
    PineconeRetriever,
    embed_query_with_usage,
    hybrid_rerank,
    load_cached_retriever,
    prune_and_balance_contexts,
)

if TYPE_CHECKING:
    from google import genai


class GraphState(TypedDict, total=False):
    """LangGraph state shared across all pipeline nodes."""

    question: str
    history: list[ChatTurn]
    sanitized_question: str
    pii_found: list[str]
    blocked_reason: str | None
    contexts: list[RetrievedChunk]
    answer: str
    sources: list[SourceCitation]
    flags: list[str]
    token_usage: dict[str, Any]
    api_usage_records: list[dict[str, Any]]
    retrieval_stats: dict[str, Any]
    cache_status: str
    query_embedding: list[float]
    model_used: str
    request_id: str
    conversation_id: str | None
    user_hash: str | None
    performance_telemetry: dict[str, Any]


@lru_cache(maxsize=2)
def _cached_semantic_cache(
    pinecone_api_key: str,
    index_host: str,
    cache_namespace: str,
    cache_version: str,
    semantic_threshold: float,
) -> TwoTierSemanticCache:
    """Reuse TwoTierSemanticCache across warm serverless invocations."""
    return TwoTierSemanticCache(
        pinecone_api_key=pinecone_api_key,
        index_host=index_host,
        cache_namespace=cache_namespace,
        cache_version=cache_version,
        semantic_threshold=semantic_threshold,
    )


def get_semantic_cache(settings: Settings) -> TwoTierSemanticCache | None:
    """Return configured TwoTierSemanticCache when enabled, else None."""
    if not settings.enable_semantic_cache:
        return None
    pc_key = (
        ""
        if settings._is_unset_or_placeholder(settings.pinecone_api_key)
        else settings.pinecone_api_key.strip()
    )
    pc_host = (
        ""
        if settings._is_unset_or_placeholder(settings.pinecone_index_host)
        else settings.pinecone_index_host.strip()
    )
    return _cached_semantic_cache(
        pc_key,
        pc_host,
        f"{settings.pinecone_namespace}-cache",
        settings.cache_version,
        settings.semantic_cache_threshold,
    )


_INT_USAGE_KEYS = {
    "prompt_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "tool_use_prompt_tokens",
    "cached_content_tokens",
    "embedding_tokens",
    "embedding_calls",
    "llm_calls",
    "llm_retries",
    "embedding_chars",
}

_ACTIVE_TELEMETRY: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "brightwave_active_telemetry",
    default=None,
)


def _record_active_telemetry(
    *,
    token_usage_delta: dict[str, Any] | None = None,
    api_records: list[dict[str, Any]] | None = None,
    **fields: Any,
) -> None:
    """Persist intermediate token usage and API records immediately so downstream errors never lose them."""
    bag = _ACTIVE_TELEMETRY.get()
    if bag is None:
        return
    if token_usage_delta:
        bag["token_usage"] = _merge_usage(bag.get("token_usage", {}), token_usage_delta)
    if api_records:
        existing: list[dict[str, Any]] = list(bag.get("api_usage_records", []))
        seen = {
            (
                str(r.get("provider") or "google").lower(),
                str(r.get("request_id") or ""),
                str(r.get("api_call_type") or "generator"),
                int(r.get("attempt_number") or 1),
            )
            for r in existing
        }
        for rec in api_records:
            key = (
                str(rec.get("provider") or "google").lower(),
                str(rec.get("request_id") or ""),
                str(rec.get("api_call_type") or "generator"),
                int(rec.get("attempt_number") or 1),
            )
            if key not in seen:
                seen.add(key)
                existing.append(rec)
        bag["api_usage_records"] = existing
    for key, val in fields.items():
        if val is not None or key == "blocked_reason":
            bag[key] = val


def _merge_usage(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge token counts across nodes without coercing missing (None) values to zero."""
    merged = dict(base)
    for key, val in extra.items():
        if key in _INT_USAGE_KEYS:
            if val is None:
                merged.setdefault(key, None)
                continue
            existing = merged.get(key)
            merged[key] = (int(existing) if isinstance(existing, int) else 0) + int(val)
        elif key in {"prompt_tokens_details", "candidates_tokens_details"}:
            if isinstance(val, dict):
                prev = dict(merged.get(key) or {})
                for mod, cnt in val.items():
                    prev[mod] = prev.get(mod, 0) + int(cnt)
                merged[key] = prev
            else:
                merged.setdefault(key, None)
        elif key == "usage_available":
            if val is True:
                merged[key] = True
            elif key not in merged:
                merged[key] = bool(val)
        elif val is not None:
            merged[key] = val
    return merged


def _build_api_usage_record(
    *,
    request_id: str,
    user_id: str,
    conversation_id: str | None,
    model: str,
    api_call_type: Literal["embedding", "generator"],
    usage: dict[str, Any],
    attempt_number: int = 1,
    request_status: Literal["success", "error", "retried"] = "success",
    pricing_tier: str = "standard",
    usage_available: bool | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build normalized traceable API usage record matching api_usage_records schema."""
    if api_call_type == "embedding":
        emb_tok = usage.get("embedding_tokens")
        resolved_avail = (emb_tok is not None) if usage_available is None else bool(usage_available)
        cost_info = calculate_api_call_cost(
            model_name=model,
            api_call_type="embedding",
            embedding_tokens=emb_tok,
            pricing_tier=pricing_tier,
        )
        return {
            "request_id": request_id,
            "user_id": user_id,
            "conversation_id": conversation_id,
            "provider": "google",
            "model": model,
            "api_call_type": "embedding",
            "attempt_number": attempt_number,
            "request_status": request_status,
            "usage_available": resolved_avail,
            "error_type": error_type,
            "error_message": error_message,
            "raw_usage_metadata": usage.get("embedding_raw_usage_metadata"),
            "normalized_tokens": {
                "embedding_tokens": emb_tok,
                "token_source": usage.get("token_source") or "unavailable",
                "embedding_chars": usage.get("embedding_chars"),
            },
            "estimated_cost_usd": cost_info.get("total_cost_usd"),
            "paid_tier_estimated_cost_usd": cost_info.get("paid_tier_estimated_cost_usd"),
            "verified_billing_cost_usd": None,
            "cost_status": cost_info.get("cost_status"),
            "pricing_tier": cost_info.get("pricing_tier"),
            "pricing_effective_date": cost_info.get("effective_date"),
            "timestamp": datetime.now(UTC).isoformat(),
            "sync_source": "gemini_sdk",
        }

    resolved_avail = (
        usage_available
        if usage_available is not None
        else (usage.get("total_tokens") is not None or usage.get("prompt_tokens") is not None)
    )
    cost_info = calculate_api_call_cost(
        model_name=model,
        api_call_type="generator",
        prompt_tokens=usage.get("prompt_tokens"),
        visible_output_tokens=usage.get("output_tokens"),
        reasoning_tokens=usage.get("reasoning_tokens"),
        cached_content_tokens=usage.get("cached_content_tokens"),
        tool_use_prompt_tokens=usage.get("tool_use_prompt_tokens"),
        pricing_tier=pricing_tier,
    )
    return {
        "request_id": request_id,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "provider": "google",
        "model": model,
        "api_call_type": "generator",
        "attempt_number": attempt_number,
        "request_status": request_status,
        "usage_available": bool(resolved_avail),
        "error_type": error_type,
        "error_message": error_message,
        "raw_usage_metadata": usage.get("raw_usage_metadata"),
        "normalized_tokens": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": usage.get("reasoning_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "tool_use_prompt_tokens": usage.get("tool_use_prompt_tokens"),
            "cached_content_tokens": usage.get("cached_content_tokens"),
            "prompt_tokens_details": usage.get("prompt_tokens_details"),
            "candidates_tokens_details": usage.get("candidates_tokens_details"),
        },
        "estimated_cost_usd": cost_info.get("total_cost_usd"),
        "paid_tier_estimated_cost_usd": cost_info.get("paid_tier_estimated_cost_usd"),
        "verified_billing_cost_usd": None,
        "cost_status": cost_info.get("cost_status"),
        "pricing_tier": cost_info.get("pricing_tier"),
        "pricing_effective_date": cost_info.get("effective_date"),
        "timestamp": datetime.now(UTC).isoformat(),
        "sync_source": "gemini_sdk",
    }


def _attach_span_metadata(metadata: dict[str, Any]) -> None:
    """Attach non-PII metadata to the active LangSmith run if tracing is active."""
    run_tree = get_current_run_tree()
    if run_tree is not None:
        run_tree.add_metadata(sanitize_langsmith_payload(metadata))


def build_rag_graph(
    *,
    settings: Settings | None = None,
    retriever: PineconeRetriever | None = None,
    genai_client: genai.Client | None = None,
    semantic_cache: TwoTierSemanticCache | None = None,
    enable_guardrails: bool = True,
) -> Any:
    """Compile the stateless LangGraph StateGraph for policy RAG."""
    cfg = settings or get_settings()
    active_cache = semantic_cache if semantic_cache is not None else get_semantic_cache(cfg)

    def _get_retriever() -> PineconeRetriever:
        if retriever is not None:
            return retriever
        pc_key, pc_host = cfg.require_pinecone_config()
        return load_cached_retriever(pc_key, pc_host, cfg.pinecone_namespace)

    @traceable(
        name="input_guardrail",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def input_guardrail_node(state: GraphState) -> GraphState:
        raw_question = state.get("question", "")
        clean_history = sanitize_history(state.get("history", []))
        prior_pii = list(state.get("pii_found", []))
        prior_flags = list(state.get("flags", []))

        if not enable_guardrails:
            sanitized = raw_question.strip()
            _attach_span_metadata({"guardrails_enabled": False})
            return {
                "question": sanitized,
                "history": clean_history,
                "sanitized_question": sanitized,
                "pii_found": prior_pii,
                "blocked_reason": None,
                "flags": prior_flags,
                "token_usage": {},
                "cache_status": "miss",
            }

        api_key = cfg.google_api_key if not cfg._is_unset_or_placeholder(cfg.google_api_key) else ""
        llm_model = cfg.gemini_model if not cfg._is_unset_or_placeholder(cfg.gemini_model) else ""
        result = run_input_guardrails(
            raw_question,
            max_input_chars=cfg.max_input_chars,
            enable_llm_injection_check=cfg.enable_llm_injection_check,
            api_key=api_key,
            llm_model=llm_model,
            client=genai_client,
        )
        merged_pii = list(dict.fromkeys(prior_pii + result.pii_found))
        merged_flags = list(dict.fromkeys(prior_flags + result.flags))

        # Tier-1 Exact Cache check (only for clean, single-turn, non-PII, allowed questions).
        if (
            active_cache is not None
            and result.blocked_reason is None
            and not merged_pii
            and not clean_history
        ):
            hit = active_cache.lookup_exact(result.sanitized_question)
            if hit is not None:
                merged_flags.append("cache_hit")
                _record_active_telemetry(
                    token_usage_delta=result.token_usage,
                    cache_status="exact",
                    flags=merged_flags,
                    blocked_reason=None,
                )
                _attach_span_metadata({"cache_status": "exact", "flags": merged_flags})
                return {
                    "question": result.sanitized_question,
                    "history": clean_history,
                    "sanitized_question": result.sanitized_question,
                    "pii_found": merged_pii,
                    "blocked_reason": None,
                    "answer": hit.answer,
                    "sources": hit.sources,
                    "flags": merged_flags,
                    "token_usage": result.token_usage,
                    "cache_status": "exact",
                }

        _record_active_telemetry(
            token_usage_delta=result.token_usage,
            flags=merged_flags,
            blocked_reason=result.blocked_reason,
            cache_status="miss",
        )
        _attach_span_metadata(
            {
                "flags": merged_flags,
                "pii_types": merged_pii,
                "blocked_reason": result.blocked_reason,
                "cache_status": "miss",
            }
        )
        updates: GraphState = {
            "question": result.sanitized_question,
            "history": clean_history,
            "sanitized_question": result.sanitized_question,
            "pii_found": merged_pii,
            "blocked_reason": result.blocked_reason,
            "flags": merged_flags,
            "token_usage": result.token_usage,
            "cache_status": "miss",
        }
        if result.refusal_message is not None:
            updates["answer"] = result.refusal_message
        return updates

    @traceable(
        name="retrieve",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def retrieve_node(state: GraphState) -> GraphState:
        active_retriever = _get_retriever()
        query = state.get("sanitized_question", "")
        history = state.get("history", [])
        pii_found = state.get("pii_found", [])
        flags = list(state.get("flags", []))

        retrieval_query = query
        if history and len(query.split()) <= 7:
            prior_user_msgs = [t.content for t in history if t.role == "user"]
            if prior_user_msgs:
                retrieval_query = f"{prior_user_msgs[-1]} {query}"

        api_key = cfg.require_api_key()
        embed_model = cfg.require_embed_model()
        req_id = state.get("request_id") or str(uuid.uuid4())
        u_id = state.get("user_hash") or "anonymous"
        conv_id = state.get("conversation_id")

        embedding_latency_ms: float | None = None
        vector_search_latency_ms: float | None = None
        try:
            embedding_started = time.perf_counter()
            query_vec, raw_embed_usage = embed_query_with_usage(
                retrieval_query,
                api_key=api_key,
                model=embed_model,
                client=genai_client,
            )
            embedding_latency_ms = round((time.perf_counter() - embedding_started) * 1000.0, 2)
            _record_active_telemetry(embedding_latency_ms=embedding_latency_ms)
        except Exception as exc:
            failed_emb_usage = {
                "embedding_calls": 1,
                "embedding_tokens": None,
                "token_source": "unavailable",
                "embedding_chars": len(retrieval_query),
            }
            failed_emb_rec = _build_api_usage_record(
                request_id=req_id,
                user_id=u_id,
                conversation_id=conv_id,
                model=embed_model,
                api_call_type="embedding",
                usage=failed_emb_usage,
                attempt_number=1,
                request_status="error",
                pricing_tier=cfg.gemini_pricing_tier,
                usage_available=False,
                error_type=type(exc).__name__,
                error_message=str(exc)[:300],
            )
            _record_active_telemetry(
                token_usage_delta=failed_emb_usage,
                api_records=[failed_emb_rec],
                embed_model=embed_model,
            )
            _attach_span_metadata(
                {
                    "embed_model": embed_model,
                    "embedding_calls": 1,
                    "embedding_tokens": None,
                    "token_source": "unavailable",
                    "error_type": type(exc).__name__,
                }
            )
            raise

        embed_usage = _merge_usage(state.get("token_usage", {}), raw_embed_usage)
        emb_record = _build_api_usage_record(
            request_id=req_id,
            user_id=u_id,
            conversation_id=conv_id,
            model=embed_model,
            api_call_type="embedding",
            usage=raw_embed_usage,
            pricing_tier=cfg.gemini_pricing_tier,
        )
        records = list(state.get("api_usage_records", []))
        records.append(emb_record)
        _record_active_telemetry(
            token_usage_delta=raw_embed_usage,
            api_records=[emb_record],
            embed_model=embed_model,
        )

        # Tier-2 Pinecone Semantic Cache lookup for clean single-turn queries.
        if active_cache is not None and not history and not pii_found:
            sem_hit = active_cache.lookup_semantic(query_vec)
            if sem_hit is not None:
                if "cache_hit" not in flags:
                    flags.append("cache_hit")
                _record_active_telemetry(cache_status="semantic", flags=flags)
                _attach_span_metadata(
                    {
                        "cache_status": "semantic",
                        "cache_similarity": round(sem_hit.similarity, 4),
                        **raw_embed_usage,
                    }
                )
                return {
                    "performance_telemetry": {
                        **(state.get("performance_telemetry") or {}),
                        "embedding_latency_ms": embedding_latency_ms,
                    },
                    "cache_status": "semantic",
                    "answer": sem_hit.answer,
                    "sources": sem_hit.sources,
                    "flags": flags,
                    "query_embedding": query_vec,
                    "token_usage": embed_usage,
                    "api_usage_records": records,
                }

        retrieval_started = time.perf_counter()
        contexts = active_retriever.query_by_vector(query_vec, top_k=cfg.top_k)
        if cfg.enable_hybrid_rerank:
            contexts = hybrid_rerank(retrieval_query, contexts)
        vector_search_latency_ms = round((time.perf_counter() - retrieval_started) * 1000.0, 2)
        _record_active_telemetry(vector_search_latency_ms=vector_search_latency_ms)
        _attach_span_metadata(
            {
                "embed_model": embed_model,
                "top_k": cfg.top_k,
                "hybrid_rerank_enabled": cfg.enable_hybrid_rerank,
                **raw_embed_usage,
                "chunk_ids": [c.chunk_id for c in contexts],
                "scores": [round(c.score, 4) for c in contexts],
            }
        )
        return {
            "performance_telemetry": {
                **(state.get("performance_telemetry") or {}),
                "embedding_latency_ms": embedding_latency_ms,
                "vector_search_latency_ms": vector_search_latency_ms,
            },
            "contexts": contexts,
            "query_embedding": query_vec,
            "cache_status": "miss",
            "token_usage": embed_usage,
            "api_usage_records": records,
        }

    @traceable(
        name="grade_context",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def grade_context_node(state: GraphState) -> GraphState:
        raw_contexts = state.get("contexts", [])
        flags = list(state.get("flags", []))
        best_score = max((c.score for c in raw_contexts), default=0.0)

        pruned = prune_and_balance_contexts(
            raw_contexts,
            max_chunks=cfg.max_context_chunks,
            score_gap=cfg.context_score_gap,
            min_threshold=cfg.similarity_threshold,
            max_chars=cfg.max_context_chars,
        )

        if not pruned:
            flags.append("low_retrieval_score")
            stats = {
                "best_score": round(best_score, 4),
                "avg_score": round(best_score, 4),
                "raw_chunks": len(raw_contexts),
                "kept_chunks": 0,
                "raw_chunk_scores": [round(float(c.score), 4) for c in raw_contexts],
                "kept_chunk_scores": [],
            }
            _attach_span_metadata(
                {
                    **stats,
                    "threshold": cfg.similarity_threshold,
                    "passed": False,
                }
            )
            return {
                "blocked_reason": "not_found",
                "answer": NOT_FOUND_MESSAGE,
                "flags": flags,
                "contexts": [],
                "retrieval_stats": stats,
            }

        if len(pruned) < len(raw_contexts):
            flags.append("context_pruned")

        avg_score = round(sum(c.score for c in pruned) / len(pruned), 4)
        stats = {
            "best_score": round(best_score, 4),
            "avg_score": avg_score,
            "kept_chunks": len(pruned),
            "raw_chunks": len(raw_contexts),
            "raw_chunk_scores": [round(float(c.score), 4) for c in raw_contexts],
            "kept_chunk_scores": [round(float(c.score), 4) for c in pruned],
        }
        _record_active_telemetry(retrieval_stats=stats, flags=flags)
        _attach_span_metadata(
            {
                **stats,
                "threshold": cfg.similarity_threshold,
                "passed": True,
            }
        )
        return {"blocked_reason": None, "flags": flags, "contexts": pruned, "retrieval_stats": stats}

    @traceable(
        name="generate",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def generate_node(state: GraphState) -> GraphState:
        api_key = cfg.require_api_key()
        contexts = state.get("contexts", [])
        history = state.get("history", [])
        question = state.get("sanitized_question", "")

        # Confidence-based model routing: use GEMINI_FAST_MODEL on high-confidence single-doc queries.
        best_score = max((c.score for c in contexts), default=0.0)
        distinct_files = {c.source_file for c in contexts}
        use_fast = (
            not cfg._is_unset_or_placeholder(cfg.gemini_fast_model)
            and best_score >= 0.68
            and len(distinct_files) == 1
        )
        llm_model = cfg.gemini_fast_model.strip() if use_fast else cfg.require_llm_model()
        req_id = state.get("request_id") or str(uuid.uuid4())
        u_id = state.get("user_hash") or "anonymous"
        conv_id = state.get("conversation_id")

        def _convert_attempt(att: dict[str, Any]) -> dict[str, Any]:
            return _build_api_usage_record(
                request_id=req_id,
                user_id=u_id,
                conversation_id=conv_id,
                model=str(att.get("model") or llm_model),
                api_call_type="generator",
                usage=att.get("usage") or {},
                attempt_number=int(att.get("attempt_number") or 1),
                request_status=att.get("status") or "success",
                pricing_tier=cfg.gemini_pricing_tier,
                usage_available=att.get("usage_available"),
                error_type=att.get("error_type"),
                error_message=att.get("error_message"),
            )

        def _on_attempt(att: dict[str, Any]) -> None:
            rec = _convert_attempt(att)
            _record_active_telemetry(api_records=[rec], model_used=llm_model)

        try:
            llm_result = generate_policy_answer(
                question=question,
                contexts=contexts,
                history=history,
                api_key=api_key,
                model=llm_model,
                client=genai_client,
                on_attempt=_on_attempt,
            )
        except LLMGenerationError as exc:
            failed_agg = _aggregate_attempt_usage(exc.attempt_records)
            failed_records = [_convert_attempt(att) for att in exc.attempt_records]
            _record_active_telemetry(
                token_usage_delta=failed_agg,
                api_records=failed_records,
                model_used=llm_model,
            )
            _attach_span_metadata(
                {
                    "llm_model": llm_model,
                    "token_usage": failed_agg,
                    "api_usage_records": failed_records,
                    "error_type": type(exc.last_error).__name__ if exc.last_error else type(exc).__name__,
                }
            )
            raise

        flags = list(state.get("flags", []))
        if use_fast:
            flags.append("fast_model_routed")
        answer = llm_result.data.answer.strip()
        if not llm_result.data.found_in_context or answer == NOT_FOUND_MESSAGE:
            answer = NOT_FOUND_MESSAGE
            if "not_found_in_context" not in flags:
                flags.append("not_found_in_context")

        _record_active_telemetry(
            generation_latency_ms=llm_result.performance_metrics.get("generation_duration_ms"),
            **{f"generation_{k}": v for k, v in llm_result.performance_metrics.items()},
        )
        usage = _merge_usage(state.get("token_usage", {}), llm_result.token_usage)
        records = list(state.get("api_usage_records", []))
        new_gen_records: list[dict[str, Any]] = []
        if llm_result.attempt_records:
            new_gen_records = [_convert_attempt(att) for att in llm_result.attempt_records]
        elif llm_result.token_usage:
            new_gen_records = [
                _build_api_usage_record(
                    request_id=req_id,
                    user_id=u_id,
                    conversation_id=conv_id,
                    model=llm_model,
                    api_call_type="generator",
                    usage=llm_result.token_usage,
                    pricing_tier=cfg.gemini_pricing_tier,
                )
            ]
        records.extend(new_gen_records)
        _record_active_telemetry(
            token_usage_delta=llm_result.token_usage,
            api_records=new_gen_records,
            model_used=llm_model,
            flags=flags,
        )
        _attach_span_metadata(
            {
                "llm_model": llm_model,
                "found_in_context": llm_result.data.found_in_context,
                "token_usage": llm_result.token_usage,
            }
        )
        return {
            "performance_telemetry": {
                **(state.get("performance_telemetry") or {}),
                **llm_result.performance_metrics,
            },
            "answer": answer,
            "flags": flags,
            "token_usage": usage,
            "api_usage_records": records,
            "model_used": llm_model,
        }

    @traceable(
        name="output_guardrail",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def output_guardrail_node(state: GraphState) -> GraphState:
        flags = list(state.get("flags", []))
        answer = state.get("answer", NOT_FOUND_MESSAGE)
        if not enable_guardrails:
            return {"answer": answer, "flags": flags}

        contexts = state.get("contexts", [])
        best_score = max((c.score for c in contexts), default=0.0)
        distinct_files = {c.source_file for c in contexts}
        run_groundedness = cfg.enable_groundedness_check or (
            cfg.enable_selective_groundedness and (best_score < 0.65 or len(distinct_files) > 1)
        )

        api_key = cfg.google_api_key if not cfg._is_unset_or_placeholder(cfg.google_api_key) else ""
        llm_model = cfg.gemini_model if not cfg._is_unset_or_placeholder(cfg.gemini_model) else ""
        result = run_output_guardrails(
            answer,
            contexts=contexts,
            blocked_reason=state.get("blocked_reason"),
            enable_groundedness_check=run_groundedness,
            api_key=api_key,
            llm_model=llm_model,
            client=genai_client,
        )
        merged_flags = list(dict.fromkeys(flags + result.flags))
        usage = _merge_usage(state.get("token_usage", {}), result.token_usage)
        updates: GraphState = {
            "answer": result.answer,
            "flags": merged_flags,
            "token_usage": usage,
        }
        if result.token_usage:
            _record_active_telemetry(token_usage_delta=result.token_usage, flags=merged_flags)
        else:
            _record_active_telemetry(flags=merged_flags)
        if not result.citation_valid:
            updates["blocked_reason"] = "output_guardrail_fallback"
            _record_active_telemetry(blocked_reason="output_guardrail_fallback")
        _attach_span_metadata({"flags": merged_flags, "citation_valid": result.citation_valid})
        return updates

    @traceable(
        name="respond",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def respond_node(state: GraphState) -> GraphState:
        answer = state.get("answer", NOT_FOUND_MESSAGE)
        blocked_reason = state.get("blocked_reason")
        cache_status = state.get("cache_status", "miss")
        contexts = state.get("contexts", [])

        if cache_status in {"exact", "semantic"}:
            sources = list(state.get("sources", []))
        elif blocked_reason is not None or answer == NOT_FOUND_MESSAGE:
            sources = []
        else:
            sources = [
                SourceCitation(
                    chunk_id=chunk.chunk_id,
                    file=chunk.source_file,
                    page=chunk.page,
                    snippet=chunk.text,
                    score=round(chunk.score, 4),
                )
                for chunk in contexts
            ]
            if (
                active_cache is not None
                and not state.get("pii_found")
                and not state.get("history")
            ):
                active_cache.store(
                    question=state.get("sanitized_question", ""),
                    query_embedding=state.get("query_embedding"),
                    answer=answer,
                    sources=sources,
                )

        _attach_span_metadata(
            {
                "source_count": len(sources),
                "flags": state.get("flags", []),
                "token_usage": state.get("token_usage", {}),
                "cache_status": cache_status,
            }
        )
        return {"answer": answer, "sources": sources}

    def route_after_input(state: GraphState) -> Literal["output_guardrail", "respond", "retrieve"]:
        if state.get("cache_status") == "exact":
            return "respond"
        if state.get("blocked_reason") is not None:
            return "output_guardrail"
        return "retrieve"

    def route_after_retrieve(state: GraphState) -> Literal["respond", "grade_context"]:
        if state.get("cache_status") == "semantic":
            return "respond"
        return "grade_context"

    def route_after_grade(state: GraphState) -> Literal["output_guardrail", "generate"]:
        if state.get("blocked_reason") is not None:
            return "output_guardrail"
        return "generate"

    # Wrap graph nodes once to capture stage durations without changing node behavior.
    def _with_stage_timing(stage_name: str, node_fn: Any) -> Any:
        def _timed(state: GraphState) -> GraphState:
            stage_started = time.perf_counter()
            updates: GraphState = {}
            try:
                updates = node_fn(state)
                return updates
            finally:
                elapsed = round((time.perf_counter() - stage_started) * 1000.0, 2)
                bag = _ACTIVE_TELEMETRY.get()
                current_perf = dict(state.get("performance_telemetry") or {})
                current_perf.update(updates.get("performance_telemetry") or {})
                stage_timings = dict(current_perf.get("stage_timings_ms") or {})
                stage_timings[stage_name] = round(float(stage_timings.get(stage_name, 0.0)) + elapsed, 2)
                current_perf["stage_timings_ms"] = stage_timings
                updates["performance_telemetry"] = current_perf
                if bag is not None:
                    bag["stage_timings_ms"] = stage_timings
        return _timed

    input_guardrail_node = _with_stage_timing("input_guardrail", input_guardrail_node)
    retrieve_node = _with_stage_timing("retrieval_pipeline", retrieve_node)
    grade_context_node = _with_stage_timing("context_processing", grade_context_node)
    generate_node = _with_stage_timing("llm_generation", generate_node)
    output_guardrail_node = _with_stage_timing("output_guardrail", output_guardrail_node)
    respond_node = _with_stage_timing("response_finalization", respond_node)

    builder = StateGraph(GraphState)
    builder.add_node("input_guardrail", input_guardrail_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_context", grade_context_node)
    builder.add_node("generate", generate_node)
    builder.add_node("output_guardrail", output_guardrail_node)
    builder.add_node("respond", respond_node)

    builder.add_edge(START, "input_guardrail")
    builder.add_conditional_edges(
        "input_guardrail",
        route_after_input,
        {
            "output_guardrail": "output_guardrail",
            "respond": "respond",
            "retrieve": "retrieve",
        },
    )
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"respond": "respond", "grade_context": "grade_context"},
    )
    builder.add_conditional_edges(
        "grade_context",
        route_after_grade,
        {"output_guardrail": "output_guardrail", "generate": "generate"},
    )
    builder.add_edge("generate", "output_guardrail")
    builder.add_edge("output_guardrail", "respond")
    builder.add_edge("respond", END)

    return builder.compile()


def run_pipeline(
    question: str,
    *,
    history: list[ChatTurn] | None = None,
    settings: Settings | None = None,
    retriever: PineconeRetriever | None = None,
    genai_client: genai.Client | None = None,
    semantic_cache: TwoTierSemanticCache | None = None,
    enable_guardrails: bool = True,
    extra_tags: list[str] | None = None,
    user_hash: str | None = None,
    conversation_id: str | None = None,
    request_id: str | None = None,
) -> ChatResponse:
    """Execute the stateless RAG pipeline end-to-end with LangSmith tracing and PII scrubbing."""
    cfg = settings or get_settings()
    configure_langsmith_env(cfg)
    ls_client = get_langsmith_client(cfg)
    graph = build_rag_graph(
        settings=cfg,
        retriever=retriever,
        genai_client=genai_client,
        semantic_cache=semantic_cache,
        enable_guardrails=enable_guardrails,
    )

    clean_history = sanitize_history(history or [])
    if enable_guardrails:
        redacted_question, pre_pii_found = redact_pii(
            question, allow_brightwave_contacts=False
        )
        pre_flags = ["pii_redacted"] if pre_pii_found else []
    else:
        redacted_question = question
        pre_pii_found = []
        pre_flags = []

    pre_input = sanitize_langsmith_payload(
        {"question": redacted_question, "history": [t.model_dump() for t in clean_history]}
    )

    run_id: str | None = None
    fallback_req_id = request_id or str(uuid.uuid4())
    start = time.perf_counter()
    run_tags = [f"env:{cfg.app_env}"] + list(extra_tags or [])
    telemetry: dict[str, Any] = {
        "request_id": fallback_req_id,
        "conversation_id": conversation_id,
        "token_usage": {},
        "api_usage_records": [],
        "retrieval_stats": {},
        "stage_timings_ms": {},
        "flags": list(pre_flags),
        "blocked_reason": None,
        "cache_status": "miss",
        "model_used": cfg.gemini_model,
        "embed_model": cfg.gemini_embed_model,
    }

    @traceable(
        name="brightwave_rag_chat",
        tags=run_tags,
        project_name=cfg.langsmith_project,
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
        client=ls_client,
    )
    def _invoke_traced(payload: dict[str, Any]) -> GraphState:
        nonlocal run_id
        current_run = get_current_run_tree()
        if current_run is not None:
            run_id = str(current_run.id)
            current_run.add_metadata(
                {
                    "app_env": cfg.app_env,
                    "llm_model": cfg.gemini_model,
                    "embed_model": cfg.gemini_embed_model,
                    "pricing_tier": cfg.gemini_pricing_tier,
                    "top_k": cfg.top_k,
                    "similarity_threshold": cfg.similarity_threshold,
                    "request_id": request_id or run_id,
                    **({"conversation_id": conversation_id} if conversation_id else {}),
                }
            )
        effective_request_id = request_id or run_id or fallback_req_id
        telemetry["request_id"] = effective_request_id
        result_state: GraphState = {}
        try:
            result_state = graph.invoke(
                {
                    "question": payload["question"],
                    "history": clean_history,
                    "pii_found": pre_pii_found,
                    "flags": pre_flags,
                    "request_id": effective_request_id,
                    "conversation_id": conversation_id,
                    "user_hash": user_hash,
                    "api_usage_records": [],
                }
            )
            return result_state
        except Exception as exc:
            telemetry["error_type"] = type(exc).__name__
            if current_run is not None:
                current_run.add_metadata({"error_type": type(exc).__name__})
            raise
        finally:
            if current_run is not None:
                final_token_usage = result_state.get("token_usage") or telemetry.get("token_usage", {})
                final_api_records = (
                    result_state.get("api_usage_records") or telemetry.get("api_usage_records", [])
                )
                final_performance = result_state.get("performance_telemetry") or {}
                current_run.add_metadata(
                    {
                        "request_id": effective_request_id,
                        **({"conversation_id": conversation_id} if conversation_id else {}),
                        "embed_model": telemetry.get("embed_model", cfg.gemini_embed_model),
                        "pricing_tier": cfg.gemini_pricing_tier,
                        "token_usage": final_token_usage,
                        "api_usage_records": final_api_records,
                        "stage_timings_ms": final_performance.get("stage_timings_ms") or telemetry.get("stage_timings_ms", {}),
                        "error_type": telemetry.get("error_type"),
                        "embedding_latency_ms": final_performance.get("embedding_latency_ms", telemetry.get("embedding_latency_ms")),
                        "vector_search_latency_ms": final_performance.get("vector_search_latency_ms", telemetry.get("vector_search_latency_ms")),
                        "generation_latency_ms": final_performance.get("generation_duration_ms", telemetry.get("generation_latency_ms")),
                        **{k: v for k, v in final_performance.items() if k != "stage_timings_ms"},
                        **{k: v for k, v in telemetry.items() if k.startswith("generation_")},
                        "retrieval_stats": (
                            result_state.get("retrieval_stats") or telemetry.get("retrieval_stats", {})
                        ),
                        "source_count": len(result_state.get("sources", [])),
                        "flags": result_state.get("flags") or telemetry.get("flags", []),
                        "blocked_reason": (
                            result_state.get("blocked_reason")
                            if "blocked_reason" in result_state
                            else telemetry.get("blocked_reason")
                        ),
                        "cache_status": (
                            result_state.get("cache_status") or telemetry.get("cache_status", "miss")
                        ),
                        "model_used": (
                            result_state.get("model_used") or telemetry.get("model_used", cfg.gemini_model)
                        ),
                        **({"user_hash": user_hash} if user_hash else {}),
                    }
                )

    ctx_token = _ACTIVE_TELEMETRY.set(telemetry)
    try:
        tracing_enabled = bool(cfg.langsmith_tracing and cfg.langsmith_api_key)
        with tracing_context(
            enabled=tracing_enabled,
            project_name=cfg.langsmith_project,
            client=ls_client,
            tags=run_tags,
        ):
            final_state = _invoke_traced(pre_input)
    except Exception as exc:
        telemetry["error_type"] = type(exc).__name__
        try:
            exc._rag_telemetry = {
                "request_id": telemetry.get("request_id", fallback_req_id),
                "token_usage": telemetry.get("token_usage", {}),
                "api_usage_records": telemetry.get("api_usage_records", []),
            }
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        _ACTIVE_TELEMETRY.reset(ctx_token)
        flush_langsmith(ls_client)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return ChatResponse(
        answer=final_state.get("answer", NOT_FOUND_MESSAGE),
        sources=final_state.get("sources", []),
        flags=final_state.get("flags", []),
        latency_ms=latency_ms,
        run_id=run_id,
        metadata={
            "request_id": final_state.get("request_id", fallback_req_id),
            "conversation_id": conversation_id,
            "blocked_reason": final_state.get("blocked_reason"),
            "pii_found": final_state.get("pii_found", []),
            "token_usage": final_state.get("token_usage", {}),
            "api_usage_records": final_state.get("api_usage_records", []),
            "cache_status": final_state.get("cache_status", "miss"),
            "model_used": final_state.get("model_used", cfg.gemini_model),
            "pricing_tier": cfg.gemini_pricing_tier,
            "stage_timings_ms": telemetry.get("stage_timings_ms", {}),
            "embedding_latency_ms": telemetry.get("embedding_latency_ms"),
            "vector_search_latency_ms": telemetry.get("vector_search_latency_ms"),
            "generation_latency_ms": telemetry.get("generation_latency_ms"),
            **{k: v for k, v in telemetry.items() if k.startswith("generation_")},
        },
    )
