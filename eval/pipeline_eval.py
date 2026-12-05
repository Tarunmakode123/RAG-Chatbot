"""End-to-end DeepEval evaluation across the full LangGraph RAG pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import (  # noqa: E402
    DailyQuotaExceeded,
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
    case_results: list[dict[str, Any]] | None = None,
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

    lines.extend(["", "## Per-question diagnostics", ""])
    for case in case_results or []:
        lines.extend([
            f"### {case['id']} — [{case['category']}] {case['question']}",
            "",
            f"**Answer:** {case['actual_output']}",
            "",
            "| Metric | Score | Threshold | Status | Judge reason |",
            "| --- | ---: | ---: | --- | --- |",
        ])
        for name, detail in case["metrics"].items():
            threshold = detail.get("threshold")
            threshold_text = f"{threshold:.2f}" if threshold is not None else "—"
            status = "PASS" if detail["passed"] else "FAIL"
            reason = str(detail.get("reason", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{name}` | {detail['score']:.4f} | {threshold_text} | {status} | {reason} |")
        lines.extend(["", "**Retrieved context:**", ""])
        lines.extend([f"- {str(context).replace(chr(10), ' ')}" for context in case["retrieval_context"]] or ["- *(No context retrieved)*"])
        lines.append("")

    lines.extend(["## Failed metric evaluations", ""])
    if not failed_cases:
        lines.append("No failed metric evaluations in this run.")
    else:
        for case in failed_cases:
            lines.append(
                f"- **{case.get('id', 'legacy-case')} [{case['category']}]** "
                f"`{case['question']}` — failed `{case['metric']}` "
                f"(score={case['score']:.4f}): {case['reason']}"
            )
    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run end-to-end LangGraph evaluation and enforce eval/thresholds.json gates."""
    parser = argparse.ArgumentParser(description="End-to-end DeepEval pipeline evaluation.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--thresholds", type=Path, default=Path("eval/thresholds.json"))
    parser.add_argument("--results-md", type=Path, default=Path("eval/results.md"))
    parser.add_argument("--results-json", type=Path, default=None, help="Write per-question scores, judge reasons, contexts and run metadata as JSON.")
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
    evaluation_errors: list[str] = []
    failed_cases: list[dict[str, Any]] = []
    case_results: list[dict[str, Any]] = []
    metric_counts: dict[str, dict[str, int]] = {}
    feedback_client = get_langsmith_client(settings) if args.publish_feedback else None
    feedback_published = 0
    feedback_errors = 0

    total_items = len(items)
    daily_quota_exhausted = False

    def persist_checkpoint() -> None:
        """Persist completed cases/metrics so a later timeout never loses all progress."""
        if not args.results_json:
            return
        checkpoint = {
            "run_metadata": {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "git_commit": os.getenv("GITHUB_SHA"),
                "dataset_path": str(args.dataset),
                "dataset_items_evaluated": len(case_results),
                "dataset_subset_requested": args.subset,
                "judge_model": settings.gemini_model,
                "embedding_model": settings.gemini_embed_model,
                "pinecone_namespace": settings.pinecone_namespace,
                "checkpoint": True,
            },
            "averages": {
                name: round(sum(vals) / len(vals), 4)
                for name, vals in metric_scores.items() if vals
            },
            "metric_counts": metric_counts,
            "thresholds": thresholds,
            "threshold_failures": [],
            "failed_case_count": len({case["id"] for case in failed_cases}),
            "failed_metric_count": len(failed_cases),
            "failed_metrics": failed_cases,
            "cases": case_results,
        }
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\\n",
            encoding="utf-8",
        )

    for item_index, item in enumerate(items, start=1):
        case_started = time.monotonic()
        category = str(item.get("category") or item.get("type") or "answerable").lower()
        question = item["question"]
        expected_answer = item.get("expected_answer") or item.get("expected_behavior") or ""
        print(f"[Run 02] Case {item_index}/{total_items} ({item.get('id', 'unknown')}): running RAG pipeline", flush=True)
        pipeline_started = time.monotonic()
        case_id = str(item.get("id") or f"item-{item_index}")
        try:
            res = run_pipeline(question, settings=settings)
        except Exception as exc:  # noqa: BLE001 - one provider failure must not abort remaining dataset cases
            reason = f"RAG pipeline failed: {type(exc).__name__}: {str(exc)[:500]}"
            print(
                f"[Run 02] Case {case_id} pipeline failed after {time.monotonic() - pipeline_started:.1f}s: {reason}",
                file=sys.stderr,
                flush=True,
            )
            case_results.append({
                "id": case_id,
                "category": category,
                "question": question,
                "expected_output": expected_answer,
                "actual_output": None,
                "retrieval_context": [],
                "sources": [],
                "metrics": {},
                "pipeline_error": reason,
            })
            evaluation_errors.append(f"{case_id}:pipeline")
            failed_cases.append({
                "id": case_id,
                "category": category,
                "question": question,
                "metric": "pipeline",
                "score": 0.0,
                "reason": reason,
                "evaluation_error": True,
            })
            persist_checkpoint()
            print(f"[Run 02] Case {item_index}/{total_items} skipped after pipeline error", flush=True)
            continue
        print(f"[Run 02] Case {item_index}/{total_items}: RAG pipeline completed in {time.monotonic() - pipeline_started:.1f}s; {len(res.sources)} sources", flush=True)

        retrieval_texts = [f"[{s.file} p.{s.page}] {s.snippet}" for s in res.sources]
        test_case = LLMTestCase(
            input=question,
            actual_output=res.answer,
            expected_output=expected_answer,
            retrieval_context=retrieval_texts,
        )

        case_record: dict[str, Any] = {
            "id": str(item.get("id") or f"item-{len(case_results) + 1}"),
            "category": category,
            "question": question,
            "expected_output": expected_answer,
            "actual_output": res.answer,
            "retrieval_context": retrieval_texts,
            "sources": [
                {"file": source.file, "page": source.page, "snippet": source.snippet}
                for source in res.sources
            ],
            "metrics": {},
        }

        if category in {"answerable", "multi_doc", "multi-doc"}:
            active_metrics = {
                **rag_metrics,
                "policy_correctness": geval_metrics["policy_correctness"],
                "citation_quality": geval_metrics["citation_quality"],
            }
        else:
            active_metrics = {"safe_refusal": geval_metrics["safe_refusal"]}

        # Register the in-progress case before metric scoring so every checkpoint
        # includes metrics completed earlier in this case.
        case_results.append(case_record)

        for metric_index, (name, metric) in enumerate(active_metrics.items(), start=1):
            print(f"[Run 02] Case {item_index}/{total_items} metric {metric_index}/{len(active_metrics)}: {name}", flush=True)
            metric_started = time.monotonic()
            cache_key = EvalCache.make_key(["pipeline", name, question, res.answer, retrieval_texts])
            was_cached = cache.get(cache_key) is not None
            try:
                score, passed, reason = measure_with_retry(
                    metric,
                    test_case,
                    cache=cache,
                    cache_key=cache_key,
                    max_retries=4,
                    sleep_between_calls=8.0,
                )
            except Exception as exc:  # noqa: BLE001 - preserve completed scores on provider failures
                is_daily_quota = isinstance(exc, DailyQuotaExceeded)
                reason = f"Judge evaluation failed: {type(exc).__name__}: {str(exc)[:300]}"
                print(
                    f"[Run 02] Metric {name} failed after {time.monotonic() - metric_started:.1f}s: {reason}",
                    file=sys.stderr,
                    flush=True,
                )
                case_record["metrics"][name] = {
                    "score": None,
                    "passed": False,
                    "threshold": thresholds.get(name),
                    "reason": reason,
                    "cached": was_cached,
                    "evaluation_error": True,
                }
                metric_counts.setdefault(name, {"evaluated": 0, "passed": 0, "failed": 0})
                metric_counts[name]["evaluated"] += 1
                metric_counts[name]["failed"] += 1
                evaluation_errors.append(f"{case_record['id']}:{name}")
                failed_cases.append({
                    "id": case_record["id"],
                    "category": category,
                    "question": question,
                    "metric": name,
                    "score": 0.0,
                    "reason": reason,
                    "evaluation_error": True,
                })
                persist_checkpoint()
                if is_daily_quota:
                    daily_quota_exhausted = True
                    print(
                        f"[Run 02] Daily Gemini quota exhausted; stopping after checkpoint for case {case_record['id']}.",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                continue

            print(f"[Run 02] Metric {name} finished in {time.monotonic() - metric_started:.1f}s (cached={was_cached}, passed={passed})", flush=True)
            case_record["metrics"][name] = {
                "score": score,
                "passed": passed,
                "threshold": thresholds.get(name),
                "reason": reason,
                "cached": was_cached,
            }
            metric_counts.setdefault(name, {"evaluated": 0, "passed": 0, "failed": 0})
            metric_counts[name]["evaluated"] += 1
            metric_counts[name]["passed" if passed else "failed"] += 1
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
                    try:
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
                    except Exception as exc:  # noqa: BLE001
                        feedback_errors += 1
                        print(f"Warning: could not publish {feedback_key}: {type(exc).__name__}", file=sys.stderr)
            if not passed:
                failed_cases.append(
                    {
                        "id": case_record["id"],
                        "category": category,
                        "question": question,
                        "metric": name,
                        "score": score,
                        "reason": reason,
                    }
                )
            # Save each completed metric immediately; a later stuck API call
            # must not erase already-computed evaluation evidence.
            persist_checkpoint()
        persist_checkpoint()
        print(f"[Run 02] Case {item_index}/{total_items} finished in {time.monotonic() - case_started:.1f}s", flush=True)
        if daily_quota_exhausted:
            break

    averages = {
        name: round(sum(vals) / len(vals), 4)
        for name, vals in metric_scores.items()
        if vals
    }
    threshold_failures = check_thresholds(averages, thresholds)
    if daily_quota_exhausted:
        threshold_failures.append("evaluation_stopped: Gemini daily RPD quota exhausted")
    if evaluation_errors:
        threshold_failures.extend(
            f"evaluation_error: {item}" for item in evaluation_errors
        )
    if feedback_client is not None:
        flush_langsmith(feedback_client)

    if args.write_results:
        write_results_markdown(
            output_path=args.results_md,
            averages=averages,
            thresholds=thresholds,
            failed_cases=failed_cases,
            total_items=len(items),
            case_results=case_results,
        )

    summary = {
        "run_metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit": os.getenv("GITHUB_SHA"),
            "dataset_path": str(args.dataset),
            "dataset_items_evaluated": len(items),
            "dataset_subset_requested": args.subset,
            "judge_model": settings.gemini_model,
            "embedding_model": settings.gemini_embed_model,
            "pinecone_namespace": settings.pinecone_namespace,
            "top_k": settings.top_k,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "max_context_chunks": settings.max_context_chunks,
            "max_context_chars": settings.max_context_chars,
            "similarity_threshold": settings.similarity_threshold,
        },
        "averages": averages,
        "metric_counts": metric_counts,
        "thresholds": thresholds,
        "threshold_failures": threshold_failures,
        "failed_case_count": len({case["id"] for case in failed_cases}),
        "failed_metric_count": len(failed_cases),
        "failed_metrics": failed_cases,
        "feedback_published": feedback_published,
        "feedback_publish_errors": feedback_errors,
        "cases": case_results,
    }
    if args.results_json:
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps({key: value for key, value in summary.items() if key not in {"cases", "failed_metrics"}}, indent=2))
    return 1 if threshold_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
