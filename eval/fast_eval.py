"""Fast retrieval-only evaluation; no DeepEval judge or Gemini generation calls."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import load_golden_dataset, normalize_expected_sources  # noqa: E402
from src.rag.config import get_settings  # noqa: E402
from src.rag.retriever import PineconeRetriever  # noqa: E402


def retrieval_metrics(retrieved: list[Any], expected: list[tuple[str, int]], k: int) -> dict[str, float]:
    """Calculate ranking metrics over unique source pages, not individual chunks."""
    if k <= 0:
        raise ValueError("k must be a positive integer")

    relevant = set(expected)
    if not relevant:
        return {"hit_at_k": 1.0, "recall_at_k": 1.0, "precision_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}

    # The golden labels identify source pages. Multiple chunks from one page must
    # occupy only one rank; retain the first (highest-ranked) occurrence.
    ranked: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for chunk in retrieved:
        page = (str(chunk.source_file).strip().lower(), int(chunk.page))
        if page in seen:
            continue
        seen.add(page)
        ranked.append(page)
        if len(ranked) == k:
            break

    hits = [1 if page in relevant else 0 for page in ranked]
    unique_hits = sum(hits)
    hit = 1.0 if unique_hits else 0.0
    recall = unique_hits / len(relevant)
    precision = unique_hits / k
    reciprocal_rank = next((1.0 / (i + 1) for i, value in enumerate(hits) if value), 0.0)

    dcg = sum(value / math.log2(i + 2) for i, value in enumerate(hits))
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    ndcg = dcg / idcg if idcg else 0.0
    return {
        "hit_at_k": round(hit, 4),
        "recall_at_k": round(recall, 4),
        "precision_at_k": round(precision, 4),
        "mrr": round(reciprocal_rank, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fast retrieval evaluation without an LLM judge.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--subset", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("evaluation-artifacts/fast-results.json"))
    args = parser.parse_args(argv)

    settings = get_settings()
    top_k = args.top_k or settings.top_k
    items = load_golden_dataset(args.dataset, subset=args.subset)
    answerable = [item for item in items if str(item.get("category") or item.get("type") or "").lower() in {"answerable", "multi_doc", "multi-doc"}]
    api_key = settings.require_api_key()
    embed_model = settings.require_embed_model()
    pinecone_key, pinecone_host = settings.require_pinecone_config()
    retriever = PineconeRetriever(
        pinecone_api_key=pinecone_key,
        index_host=pinecone_host,
        namespace=settings.pinecone_namespace,
    )

    metric_values: dict[str, list[float]] = {
        "hit_at_k": [], "recall_at_k": [], "precision_at_k": [], "mrr": [], "ndcg_at_k": []
    }
    cases: list[dict[str, Any]] = []
    for item in answerable:
        expected = normalize_expected_sources(item)
        results = retriever.retrieve(
            item["question"], api_key=api_key, embed_model=embed_model,
            top_k=top_k, namespace=settings.pinecone_namespace,
        )
        scores = retrieval_metrics(results, expected, top_k)
        for name, score in scores.items():
            metric_values[name].append(score)
        cases.append({
            "id": item.get("id"),
            "category": item.get("category"),
            "question": item["question"],
            "expected_sources": [{"file": f, "page": p} for f, p in expected],
            "retrieved": [
                {"file": c.source_file, "page": c.page, "score": c.score, "chunk_id": c.chunk_id}
                for c in results
            ],
            "metrics": scores,
        })

    averages = {name: round(sum(values) / len(values), 4) if values else 0.0 for name, values in metric_values.items()}
    report = {
        "evaluation_type": "fast_retrieval_only_no_llm_judge",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": __import__("os").getenv("GITHUB_SHA"),
        "dataset_path": str(args.dataset),
        "dataset_items_selected": len(items),
        "answerable_items_evaluated": len(answerable),
        "top_k": top_k,
        "ranking_unit": "unique_source_file_page",
        "namespace": settings.pinecone_namespace,
        "embedding_model": embed_model,
        "metrics": averages,
        "cases": cases,
        "limitations": [
            "This suite evaluates retrieval ranking only; it does not measure faithfulness, answer correctness, citation quality, or safe refusal.",
            "Gemini is used only to embed each query. No Gemini generation or LLM-judge calls are made.",
            "Metrics are based on expected source file/page labels and do not assess semantic relevance within a page.",
            "Repeated chunks from the same source page count as one ranked result; Precision@K uses K as its denominator.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "cases"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
