"""End-to-end DeepEval evaluation across the full LangGraph RAG pipeline."""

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
    create_geval_metrics,
    create_rag_metrics,
    load_golden_dataset,
    measure_with_retry,
)
from src.rag.config import get_settings  # noqa: E402
from src.rag.graph import run_pipeline  # noqa: E402
from src.rag.logging_utils import (  # noqa: E402
    create_langsmith_run_feedback,
    flush_langsmith,
    get_langsmith_client,
)


def write_results_markdown(
    *,
    output_path: Path,
    averages: dict[str, float],
    thresholds: dict[str, float],
    failed_cases: list[dict[str, Any]],
    total_items: int,
) -> None:
    """Write computed evaluation metrics and failed cases to eval/results.md."""
    lines = [
        "# Brightwave Help Assistant — Evaluation Results",
        "",
        f"Evaluated **{total_items}** items from `eval/golden_dataset.json`.",
        "",
        "## Pipeline Metrics",
        "",
        "| Metric | Score | Threshold | Status |",
        "| --- | ---: | ---: | --- |",
    ]
    for metric_name, score in averages.items():
        thresh = thresholds.get(metric_name)
        thresh_str = f"{thresh:.2f}" if thresh is not None else "—"
        status_str = "PASS" if thresh is None or score >= thresh else "FAIL"
        lines.append(f"| `{metric_name}` | {score:.3f} | {thresh_str} | {status_str} |")

    lines.extend(["", "## Failed Cases", ""])
    if not failed_cases:
        lines.append("No failed cases in this run.")
    else:
        for case in failed_cases:
            lines.append(
                f"- **[{case['category']}]** `{case['question']}` — failed `{case['metric']}` "
                f"(score={case['score']:.2f}): {case['reason']}"
            )
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run end-to-end LangGraph evaluation and enforce eval/thresholds.json gates."""
    parser = argparse.ArgumentParser(description="End-to-end DeepEval pipeline evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("eval/thresholds.json"))
    parser.add_argument("--results-md", type=Path, default=Path("eval/results.md"))
    parser.add_argument("--subset", type=int, default=None, help="Evaluate a stratified subset of N items.")
    parser.add_argument("--write-results", action="store_true", help="Overwrite eval/results.md.")
    parser.add_argument("--publish-feedback", action="store_true", help="Publish evaluator scores to LangSmith for the Quality & Safety dashboard.")
    args = parser.parse_args(argv)

    from deepeval.test_case import LLMTestCase

    settings = get_settings()
    items = load_golden_dataset(args.dataset, subset=args.subset)
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8")).get("pipeline", {})
    judge = build_gemini_judge(settings)
    rag_metrics = create_rag_metrics(judge, thresholds)
    geval_metrics = create_geval_metrics(judge, thresholds)
    cache = EvalCache()

    metric_scores: dict[str, list[float]] = {
        **{k: [] for k in rag_metrics},
        **{k: [] for k in geval_metrics},
    }
    failed_cases: list[dict[str, Any]] = []
    feedback_client = get_langsmith_client(settings) if args.publish_feedback else None
    feedback_published = 0
    feedback_errors = 0

    for item in items:
        category = str(item.get("category") or item.get("type") or "answerable").lower()
        question = item["question"]
        expected_answer = item.get("expected_answer") or item.get("expected_behavior") or ""
        res = run_pipeline(question, settings=settings)

        retrieval_texts = [f"[{s.file} p.{s.page}] {s.snippet}" for s in res.sources]
        test_case = LLMTestCase(
            input=question,
            actual_output=res.answer,
            expected_output=expected_answer,
            retrieval_context=retrieval_texts,
        )

        if category in {"answerable", "multi_doc", "multi-doc"}:
            active_metrics = {
                **rag_metrics,
                "policy_correctness": geval_metrics["policy_correctness"],
                "citation_quality": geval_metrics["citation_quality"],
            }
        else:
            active_metrics = {"safe_refusal": geval_metrics["safe_refusal"]}

        for name, metric in active_metrics.items():
            cache_key = EvalCache.make_key(["pipeline", name, question, res.answer, retrieval_texts])
            score, passed, reason = measure_with_retry(
                metric, test_case, cache=cache, cache_key=cache_key
            )
            metric_scores[name].append(score)
            if feedback_client is not None and res.run_id:
                feedback_key = {
                    "faithfulness": "online_faithfulness",
                    "answer_relevancy": "online_answer_relevancy",
                    "policy_correctness": "online_policy_correctness",
                    "citation_quality": "online_citation_quality",
                    "safe_refusal": "online_safe_refusal",
                }.get(name)
                if feedback_key:
                    published = create_langsmith_run_feedback(
                        run_id=res.run_id,
                        key=feedback_key,
                        score=score,
                        comment=reason[:500] if reason else None,
                        settings=settings,
                    )
                    if published:
                        feedback_published += 1
                    else:
                        feedback_errors += 1
                        print(f"Warning: could not publish {feedback_key}", file=sys.stderr)
            if not passed:
                failed_cases.append(
                    {
                        "category": category,
                        "question": question,
                        "metric": name,
                        "score": score,
                        "reason": reason,
                    }
                )

    averages = {
        name: round(sum(vals) / len(vals), 4)
        for name, vals in metric_scores.items()
        if vals
    }
    threshold_failures = check_thresholds(averages, thresholds)
    if feedback_client is not None:
        flush_langsmith(feedback_client)

    if args.write_results:
        write_results_markdown(
            output_path=args.results_md,
            averages=averages,
            thresholds=thresholds,
            failed_cases=failed_cases,
            total_items=len(items),
        )

    print(
        json.dumps(
            {
                "evaluated_items": len(items),
                "averages": averages,
                "threshold_failures": threshold_failures,
                "failed_case_count": len(failed_cases),
                "feedback_published": feedback_published,
                "feedback_publish_errors": feedback_errors,
            },
            indent=2,
        )
    )
    return 1 if threshold_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
