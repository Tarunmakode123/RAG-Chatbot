"""Component-level DeepEval evaluation for retriever, generator, and chunk-size experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import (  # noqa: E402
    EvalCache,
    build_gemini_judge,
    check_thresholds,
    create_rag_metrics,
    hit_at_k,
    load_golden_dataset,
    measure_with_retry,
    normalize_expected_sources,
)
from src.rag.config import get_settings  # noqa: E402
from src.rag.llm import generate_policy_answer  # noqa: E402
from src.rag.retriever import PineconeRetriever  # noqa: E402


def _answerable_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter golden dataset items that expect grounded policy answers."""
    return [
        item
        for item in items
        if str(item.get("category") or item.get("type") or "").lower()
        in {"answerable", "multi_doc", "multi-doc", ""}
    ]


def evaluate_retriever(
    *,
    namespace: str,
    items: list[dict[str, Any]],
    top_k: int,
    thresholds: dict[str, float],
    cache: EvalCache,
) -> dict[str, float]:
    """Measure Hit@k and DeepEval Contextual Recall/Precision/Relevancy for a Pinecone namespace."""
    from deepeval.test_case import LLMTestCase

    settings = get_settings()
    api_key = settings.require_api_key()
    embed_model = settings.require_embed_model()
    pc_key, pc_host = settings.require_pinecone_config()
    retriever = PineconeRetriever(
        pinecone_api_key=pc_key,
        index_host=pc_host,
        namespace=namespace,
    )
    judge = build_gemini_judge(settings)
    metrics = create_rag_metrics(judge, thresholds)

    answerable = _answerable_items(items)
    scores: dict[str, list[float]] = {
        "hit_at_k": [],
        "contextual_recall": [],
        "contextual_precision": [],
        "contextual_relevancy": [],
    }

    for item in answerable:
        question = item["question"]
        expected_answer = item.get("expected_answer", "")
        expected_sources = normalize_expected_sources(item)

        retrieved = retriever.retrieve(
            question,
            api_key=api_key,
            embed_model=embed_model,
            top_k=top_k,
            namespace=namespace,
        )
        scores["hit_at_k"].append(hit_at_k(retrieved, expected_sources, k=top_k))

        retrieval_texts = [f"[{c.source_file} p.{c.page}] {c.text}" for c in retrieved]
        test_case = LLMTestCase(
            input=question,
            actual_output=expected_answer,
            expected_output=expected_answer,
            retrieval_context=retrieval_texts,
        )

        for key in ("contextual_recall", "contextual_precision", "contextual_relevancy"):
            cache_key = EvalCache.make_key(["comp_ret", namespace, key, question, retrieval_texts])
            score, _, _ = measure_with_retry(metrics[key], test_case, cache=cache, cache_key=cache_key)
            scores[key].append(score)

    return {k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in scores.items()}


def evaluate_generator(
    *,
    namespace: str,
    items: list[dict[str, Any]],
    top_k: int,
    thresholds: dict[str, float],
    cache: EvalCache,
) -> dict[str, float]:
    """Measure generator Faithfulness and Answer Relevancy on fixed retrieved contexts."""
    from deepeval.test_case import LLMTestCase

    settings = get_settings()
    api_key = settings.require_api_key()
    embed_model = settings.require_embed_model()
    llm_model = settings.require_llm_model()
    pc_key, pc_host = settings.require_pinecone_config()
    retriever = PineconeRetriever(
        pinecone_api_key=pc_key,
        index_host=pc_host,
        namespace=namespace,
    )
    judge = build_gemini_judge(settings)
    metrics = create_rag_metrics(judge, thresholds)

    answerable = _answerable_items(items)
    scores: dict[str, list[float]] = {"faithfulness": [], "answer_relevancy": []}

    for item in answerable:
        question = item["question"]
        retrieved = retriever.retrieve(
            question,
            api_key=api_key,
            embed_model=embed_model,
            top_k=top_k,
            namespace=namespace,
        )
        gen_result = generate_policy_answer(
            question=question,
            contexts=retrieved,
            history=[],
            api_key=api_key,
            model=llm_model,
        )
        retrieval_texts = [f"[{c.source_file} p.{c.page}] {c.text}" for c in retrieved]
        test_case = LLMTestCase(
            input=question,
            actual_output=gen_result.data.answer,
            retrieval_context=retrieval_texts,
        )

        for key in ("faithfulness", "answer_relevancy"):
            cache_key = EvalCache.make_key(
                ["comp_gen", key, question, gen_result.data.answer, retrieval_texts]
            )
            score, _, _ = measure_with_retry(metrics[key], test_case, cache=cache, cache_key=cache_key)
            scores[key].append(score)

    return {k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in scores.items()}


def main(argv: list[str] | None = None) -> int:
    """Run component evaluations or the 400/800/1200 chunk-size comparison experiment."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="DeepEval component & chunk-size evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("eval/thresholds.json"))
    parser.add_argument("--namespace", default=settings.pinecone_namespace)
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument(
        "--chunk-experiment",
        type=int,
        nargs="+",
        default=None,
        help="Compare retrieval metrics across <namespace-prefix>-<size> namespaces.",
    )
    parser.add_argument(
        "--namespace-prefix",
        default="chunk",
        help="Namespace prefix used by --chunk-experiment (default: chunk).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON file to save the measured chunk comparison.",
    )
    args = parser.parse_args(argv)

    items = load_golden_dataset(args.dataset, subset=args.subset)
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    cache = EvalCache()

    if args.chunk_experiment:
        comparison: dict[int, dict[str, float]] = {}
        for size in args.chunk_experiment:
            comparison[size] = evaluate_retriever(
                namespace=f"{args.namespace_prefix}-{size}",
                items=items,
                top_k=settings.top_k,
                thresholds=thresholds.get("retriever", {}),
                cache=cache,
            )
        report = {
            "namespace_prefix": args.namespace_prefix,
            "chunk_sizes": args.chunk_experiment,
            "items_evaluated": len(_answerable_items(items)),
            "top_k": settings.top_k,
            "chunk_size_comparison": comparison,
        }
        rendered = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\\n", encoding="utf-8")
            print(f"Saved chunk-size comparison -> {args.output}")
        print(rendered)
        return 0

    ret_scores = evaluate_retriever(
        namespace=args.namespace,
        items=items,
        top_k=settings.top_k,
        thresholds=thresholds.get("retriever", {}),
        cache=cache,
    )
    gen_scores = evaluate_generator(
        namespace=args.namespace,
        items=items,
        top_k=settings.top_k,
        thresholds=thresholds.get("generator", {}),
        cache=cache,
    )

    failures = check_thresholds(ret_scores, thresholds.get("retriever", {})) + check_thresholds(
        gen_scores, thresholds.get("generator", {})
    )
    print(json.dumps({"retriever": ret_scores, "generator": gen_scores, "failures": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
