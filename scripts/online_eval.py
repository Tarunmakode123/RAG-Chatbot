"""Online evaluation: summarize LangSmith traces and score a random sample with DeepEval."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import build_gemini_judge, create_rag_metrics, measure_with_retry  # noqa: E402
from src.rag.config import get_settings  # noqa: E402
from src.rag.logging_utils import (  # noqa: E402
    create_langsmith_run_feedback,
    get_langsmith_client,
    get_langsmith_project_id,
)


def compute_trace_summary(runs: list[Any]) -> dict[str, Any]:
    """Compute latency p50/p95, error rate, guardrail block rate, and token totals from runs."""
    latencies: list[float] = []
    errors = 0
    blocked = 0
    total_tokens = 0

    for run in runs:
        if run.start_time and run.end_time:
            latencies.append((run.end_time - run.start_time).total_seconds() * 1000.0)
        if getattr(run, "error", None):
            errors += 1
        outputs = getattr(run, "outputs", None) or {}
        if outputs.get("blocked_reason") is not None:
            blocked += 1
        usage = outputs.get("token_usage") or {}
        total_tokens += int(usage.get("total_tokens", 0) or 0)

    count = len(runs)
    return {
        "total_runs": count,
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "error_rate": round(errors / count, 4) if count else 0.0,
        "guardrail_block_rate": round(blocked / count, 4) if count else 0.0,
        "total_tokens": total_tokens,
    }


async def _run_online_eval(args: argparse.Namespace) -> int:
    """Query recent root traces asynchronously, score a sample, and post feedback."""
    settings = get_settings()
    client = get_langsmith_client(settings)
    if client is None:
        print("LANGSMITH_API_KEY is not configured.", file=sys.stderr)
        return 1

    project_name = args.project or settings.langsmith_project
    project = await client.aread_project(project_name=project_name)
    project_id = str(getattr(project, "id", "") or "") or get_langsmith_project_id(settings)
    if not project_id:
        print(f"Could not resolve LangSmith project ID for {project_name!r}.", file=sys.stderr)
        return 1

    start_time = datetime.now(UTC) - timedelta(hours=args.hours)
    runs: list[Any] = []
    async for run in client.runs.query(
        project_ids=[project_id],
        is_root=True,
        min_start_time=start_time,
        page_size=100,
        selects=["ID", "INPUTS", "OUTPUTS", "START_TIME", "END_TIME", "ERROR"],
    ):
        runs.append(run)
        if len(runs) >= 100:
            break

    summary = compute_trace_summary(runs)
    answerable_runs = [
        r for r in runs
        if (r.outputs or {}).get("answer")
        and (r.outputs or {}).get("sources")
        and (r.outputs or {}).get("blocked_reason") is None
    ]
    sample_size = min(args.sample, len(answerable_runs))
    sampled = random.sample(answerable_runs, sample_size) if sample_size else []

    scored_count = 0
    if sampled:
        from deepeval.test_case import LLMTestCase

        judge = build_gemini_judge(settings)
        metrics = create_rag_metrics(judge)
        for run in sampled:
            question = str((run.inputs or {}).get("question", ""))
            answer = str((run.outputs or {}).get("answer", ""))
            sources = (run.outputs or {}).get("sources") or []
            contexts = [
                f"[{s.get('file', '')} p.{s.get('page', '')}] {s.get('snippet', '')}"
                for s in sources if isinstance(s, dict)
            ]
            tc = LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)
            for metric_key in ("faithfulness", "answer_relevancy"):
                score, _, reason = measure_with_retry(metrics[metric_key], tc)
                # Feedback writes remain synchronous; only trace retrieval uses the async API.
                feedback_ok = create_langsmith_run_feedback(
                    run_id=str(run.id),
                    key=f"online_{metric_key}",
                    score=score,
                    comment=reason[:500] if reason else None,
                    settings=settings,
                    session_id=project_id,
                )
                if not feedback_ok:
                    print(json.dumps({"event": "feedback_write_failed", "run_id": str(run.id), "key": f"online_{metric_key}"}), file=sys.stderr)
            scored_count += 1

    print(json.dumps({"summary": summary, "sampled_scored": scored_count}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI options and run the async LangSmith query workflow exactly once."""
    parser = argparse.ArgumentParser(description="Sampled online evaluation over LangSmith traces.")
    parser.add_argument("--project", default=None, help="LangSmith project name (defaults to settings).")
    parser.add_argument("--hours", type=int, default=24, help="Lookback window in hours.")
    parser.add_argument("--sample", type=int, default=10, help="Number of traces to score.")
    args = parser.parse_args(argv)
    return asyncio.run(_run_online_eval(args))

if __name__ == "__main__":
    raise SystemExit(main())
