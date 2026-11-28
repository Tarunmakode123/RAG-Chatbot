"""Stateless LangGraph RAG pipeline with guardrails and LangSmith node spans."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree, tracing_context

from src.rag.config import Settings, get_settings
from src.rag.guardrails import (
    redact_pii,
    run_input_guardrails,
    run_output_guardrails,
    sanitize_history,
)
from src.rag.llm import NOT_FOUND_MESSAGE, generate_policy_answer
from src.rag.logging_utils import (
    configure_langsmith_env,
    flush_langsmith,
    get_langsmith_client,
    sanitize_langsmith_payload,
)
from src.rag.models import ChatResponse, ChatTurn, RetrievedChunk, SourceCitation
from src.rag.retriever import PineconeRetriever, load_cached_retriever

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
    token_usage: dict[str, int]


def _merge_usage(base: dict[str, int], extra: dict[str, int]) -> dict[str, int]:
    """Sum token counts across nodes in a single request."""
    merged = dict(base)
    for key, val in extra.items():
        merged[key] = merged.get(key, 0) + int(val)
    return merged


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
    enable_guardrails: bool = True,
) -> Any:
    """Compile the stateless LangGraph StateGraph for policy RAG."""
    cfg = settings or get_settings()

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
        _attach_span_metadata(
            {
                "flags": merged_flags,
                "pii_types": merged_pii,
                "blocked_reason": result.blocked_reason,
            }
        )
        updates: GraphState = {
            # Overwrite raw question so downstream nodes & traces never retain raw PII.
            "question": result.sanitized_question,
            "history": clean_history,
            "sanitized_question": result.sanitized_question,
            "pii_found": merged_pii,
            "blocked_reason": result.blocked_reason,
            "flags": merged_flags,
            "token_usage": result.token_usage,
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
        if history and len(query.split()) <= 7:
            prior_user_msgs = [t.content for t in history if t.role == "user"]
            if prior_user_msgs:
                query = f"{prior_user_msgs[-1]} {query}"
        api_key = cfg.require_api_key()
        embed_model = cfg.require_embed_model()
        contexts = active_retriever.retrieve(
            query,
            api_key=api_key,
            embed_model=embed_model,
            top_k=cfg.top_k,
            client=genai_client,
        )
        _attach_span_metadata(
            {
                "embed_model": embed_model,
                "top_k": cfg.top_k,
                "chunk_ids": [c.chunk_id for c in contexts],
                "scores": [round(c.score, 4) for c in contexts],
            }
        )
        return {"contexts": contexts}

    @traceable(
        name="grade_context",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def grade_context_node(state: GraphState) -> GraphState:
        contexts = state.get("contexts", [])
        flags = list(state.get("flags", []))
        best_score = max((c.score for c in contexts), default=0.0)

        if not contexts or best_score < cfg.similarity_threshold:
            flags.append("low_retrieval_score")
            _attach_span_metadata(
                {
                    "best_score": round(best_score, 4),
                    "threshold": cfg.similarity_threshold,
                    "passed": False,
                }
            )
            return {
                "blocked_reason": "not_found",
                "answer": NOT_FOUND_MESSAGE,
                "flags": flags,
            }

        _attach_span_metadata(
            {
                "best_score": round(best_score, 4),
                "threshold": cfg.similarity_threshold,
                "passed": True,
            }
        )
        return {"blocked_reason": None, "flags": flags}

    @traceable(
        name="generate",
        process_inputs=sanitize_langsmith_payload,
        process_outputs=sanitize_langsmith_payload,
    )
    def generate_node(state: GraphState) -> GraphState:
        api_key = cfg.require_api_key()
        llm_model = cfg.require_llm_model()
        contexts = state.get("contexts", [])
        history = state.get("history", [])
        question = state.get("sanitized_question", "")

        llm_result = generate_policy_answer(
            question=question,
            contexts=contexts,
            history=history,
            api_key=api_key,
            model=llm_model,
            client=genai_client,
        )
        flags = list(state.get("flags", []))
        answer = llm_result.data.answer.strip()
        if not llm_result.data.found_in_context or answer == NOT_FOUND_MESSAGE:
            answer = NOT_FOUND_MESSAGE
            if "not_found_in_context" not in flags:
                flags.append("not_found_in_context")

        usage = _merge_usage(state.get("token_usage", {}), llm_result.token_usage)
        _attach_span_metadata(
            {
                "llm_model": llm_model,
                "found_in_context": llm_result.data.found_in_context,
                "token_usage": llm_result.token_usage,
            }
        )
        return {"answer": answer, "flags": flags, "token_usage": usage}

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

        api_key = cfg.google_api_key if not cfg._is_unset_or_placeholder(cfg.google_api_key) else ""
        llm_model = cfg.gemini_model if not cfg._is_unset_or_placeholder(cfg.gemini_model) else ""
        result = run_output_guardrails(
            answer,
            contexts=state.get("contexts", []),
            blocked_reason=state.get("blocked_reason"),
            enable_groundedness_check=cfg.enable_groundedness_check,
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
        if not result.citation_valid:
            updates["blocked_reason"] = "output_guardrail_fallback"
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
        contexts = state.get("contexts", [])

        if blocked_reason is not None or answer == NOT_FOUND_MESSAGE:
            sources: list[SourceCitation] = []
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

        _attach_span_metadata(
            {
                "source_count": len(sources),
                "flags": state.get("flags", []),
                "token_usage": state.get("token_usage", {}),
            }
        )
        return {"answer": answer, "sources": sources}

    def route_after_input(state: GraphState) -> Literal["output_guardrail", "retrieve"]:
        if state.get("blocked_reason") is not None:
            return "output_guardrail"
        return "retrieve"

    def route_after_grade(state: GraphState) -> Literal["output_guardrail", "generate"]:
        if state.get("blocked_reason") is not None:
            return "output_guardrail"
        return "generate"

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
        {"output_guardrail": "output_guardrail", "retrieve": "retrieve"},
    )
    builder.add_edge("retrieve", "grade_context")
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
    enable_guardrails: bool = True,
    extra_tags: list[str] | None = None,
) -> ChatResponse:
    """Execute the stateless RAG pipeline end-to-end with LangSmith tracing and PII scrubbing."""
    cfg = settings or get_settings()
    configure_langsmith_env(cfg)
    ls_client = get_langsmith_client(cfg)
    graph = build_rag_graph(
        settings=cfg,
        retriever=retriever,
        genai_client=genai_client,
        enable_guardrails=enable_guardrails,
    )

    # Pre-sanitize before passing into the traced root span so raw PII never enters LangSmith.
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
    start = time.perf_counter()

    run_tags = [f"env:{cfg.app_env}"] + list(extra_tags or [])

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
                    "top_k": cfg.top_k,
                    "similarity_threshold": cfg.similarity_threshold,
                }
            )
        result_state: GraphState = graph.invoke(
            {
                "question": payload["question"],
                "history": clean_history,
                "pii_found": pre_pii_found,
                "flags": pre_flags,
            }
        )
        if current_run is not None:
            current_run.add_metadata(
                {
                    "token_usage": result_state.get("token_usage", {}),
                    "flags": result_state.get("flags", []),
                    "blocked_reason": result_state.get("blocked_reason"),
                    "cache_status": "miss",
                }
            )
        return result_state

    try:
        tracing_enabled = bool(cfg.langsmith_tracing and cfg.langsmith_api_key)
        with tracing_context(
            enabled=tracing_enabled,
            project_name=cfg.langsmith_project,
            client=ls_client,
            tags=run_tags,
        ):
            final_state = _invoke_traced(pre_input)
    finally:
        flush_langsmith(ls_client)

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return ChatResponse(
        answer=final_state.get("answer", NOT_FOUND_MESSAGE),
        sources=final_state.get("sources", []),
        flags=final_state.get("flags", []),
        latency_ms=latency_ms,
        run_id=run_id,
        metadata={
            "blocked_reason": final_state.get("blocked_reason"),
            "pii_found": final_state.get("pii_found", []),
            "token_usage": final_state.get("token_usage", {}),
        },
    )
