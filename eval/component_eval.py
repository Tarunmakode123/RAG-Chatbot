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
from src.rag.retriever import VectorRetriever  # noqa: E402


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
    index_path: Path,
    items: list[dict[str, Any]],
    top_k: int,
    thresholds: dict[str, float],
    cache: EvalCache,
) -> dict[str, float]:
    """Measure Hit@k and DeepEval Contextual Recall/Precision/Relevancy for an index."""
    from deepeval.test_case import LLMTestCase

    settings = get_settings()
    api_key = settings.require_api_key()
    embed_model = settings.require_embed_model()
    retriever = VectorRetriever.from_file(index_path)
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
            cache_key = EvalCache.make_key(["comp_ret", str(index_path), key, question, retrieval_texts])
            score, _, _ = measure_with_retry(metrics[key], test_case, cache=cache, cache_key=cache_key)
            scores[key].append(score)

    return {k: round(sum(v) / len(v), 4) if v else 0.0 for k, v in scores.items()}


def evaluate_generator(
    *,
    index_path: Path,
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
    retriever = VectorRetriever.from_file(index_path)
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
    parser = argparse.ArgumentParser(description="DeepEval component & chunk-size evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("eval/thresholds.json"))
    parser.add_argument("--index-path", type=Path, default=Path("data/index.json"))
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument(
        "--chunk-experiment",
        type=int,
        nargs="+",
        default=None,
        help="Compare retrieval metrics across data/index_<size>.json files (e.g. 400 800 1200).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    items = load_golden_dataset(args.dataset, subset=args.subset)
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    cache = EvalCache()

    if args.chunk_experiment:
        comparison: dict[int, dict[str, float]] = {}
        for size in args.chunk_experiment:
            idx_path = Path("data") / f"index_{size}.json"
            comparison[size] = evaluate_retriever(
                index_path=idx_path,
                items=items,
                top_k=settings.top_k,
                thresholds=thresholds.get("retriever", {}),
                cache=cache,
            )
        print(json.dumps({"chunk_size_comparison": comparison}, indent=2))
        return 0

    ret_scores = evaluate_retriever(
        index_path=args.index_path,
        items=items,
        top_k=settings.top_k,
        thresholds=thresholds.get("retriever", {}),
        cache=cache,
    )
    gen_scores = evaluate_generator(
        index_path=args.index_path,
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
