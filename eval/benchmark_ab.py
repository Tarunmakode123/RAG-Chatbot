"""Reproducible Before/After benchmark runner tagged in LangSmith and saved for /analytics."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import load_golden_dataset  # noqa: E402
from src.rag.analytics import estimate_cost_usd  # noqa: E402
from src.rag.config import get_settings  # noqa: E402
from src.rag.graph import run_pipeline  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return round(ordered[lo], 2)
    w = rank - lo
    return round(ordered[lo] * (1.0 - w) + ordered[hi] * w, 2)


def _keyword_recall(items_and_outputs: list[tuple[dict[str, Any], str]]) -> float:
    """Deterministic keyword check over answerable/pii golden items with keywords."""
    checked = 0
    hits = 0
    for item, answer in items_and_outputs:
        kws = item.get("keywords") or []
        if not kws:
            continue
        checked += 1
        lower = answer.lower()
        if all(str(kw).lower() in lower for kw in kws):
            hits += 1
    return round(hits / checked, 4) if checked else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run controlled v1/v2 RAG benchmark.")
    parser.add_argument("--version", required=True, choices=["v1_baseline", "v2_advanced"])
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--sleep", type=float, default=1.0, help="Pause between items for rate limits.")
    parser.add_argument("--repeat-sample", type=int, default=0, help="Extra repeat queries to benchmark cache.")
    args = parser.parse_args(argv)

    settings = get_settings()
    # Force LangSmith tracing ON during benchmark if API key is present so runs sync to /analytics.
    if settings.langsmith_api_key:
        settings.langsmith_tracing = True

    tag_name = "v1-baseline" if args.version == "v1_baseline" else "v2-advanced"
    items = load_golden_dataset(args.dataset, subset=args.subset)

    run_items = list(items)
    if args.repeat_sample > 0:
        answerables = [i for i in items if i.get("category") == "answerable"]
        run_items.extend(answerables[: args.repeat_sample])

    latencies: list[float] = []
    prompt_tokens = 0
    output_tokens = 0
    total_tokens = 0
    cache_hits = 0
    blocked_count = 0
    pairs: list[tuple[dict[str, Any], str]] = []

    for idx, item in enumerate(run_items, start=1):
        res = run_pipeline(
            item["question"],
            settings=settings,
            extra_tags=[f"experiment:{tag_name}"],
        )
        latencies.append(res.latency_ms)
        usage = res.metadata.get("token_usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        output_tokens += int(usage.get("output_tokens", 0) or 0)
        total_tokens += int(usage.get("total_tokens", 0) or 0)
        if "cache_hit" in res.flags:
            cache_hits += 1
        if res.metadata.get("blocked_reason") not in (None, "greeting", "courtesy"):
            blocked_count += 1
        pairs.append((item, res.answer))
        print(f"[{idx}/{len(run_items)}] {item.get('id', idx)}: {res.latency_ms:.0f}ms | tokens={usage.get('total_tokens', 0)} | flags={res.flags}")
        if args.sleep > 0 and idx < len(run_items):
            time.sleep(args.sleep)

    n = len(run_items)
    est_cost = estimate_cost_usd(
        prompt_tokens,
        output_tokens,
        input_cost_per_1m=settings.gemini_input_cost_per_1m,
        output_cost_per_1m=settings.gemini_output_cost_per_1m,
    )
    record = {
        "version": tag_name,
        "timestamp": datetime.now(UTC).isoformat(),
        "items_evaluated": n,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "avg_tokens_per_query": round(total_tokens / n, 1) if n else 0.0,
        "est_cost_usd": est_cost,
        "est_cost_per_1k_usd": round((est_cost / n) * 1000.0, 4) if n else 0.0,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "cache_hit_rate": round(cache_hits / n, 4) if n else 0.0,
        "guardrail_block_rate": round(blocked_count / n, 4) if n else 0.0,
        "keyword_accuracy": _keyword_recall(pairs),
    }

    out_path = Path("data/benchmarks") / f"{args.version}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark snapshot -> {out_path}")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
