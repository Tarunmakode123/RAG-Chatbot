"""CLI test runner for the Brightwave LangGraph RAG pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.config import get_settings  # noqa: E402
from src.rag.graph import run_pipeline  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Run a single question through the LangGraph pipeline and print JSON result."""
    parser = argparse.ArgumentParser(description="Test the Brightwave LangGraph pipeline via CLI.")
    parser.add_argument("--question", "-q", required=True, help="Employee policy question.")
    parser.add_argument(
        "--no-guardrails",
        action="store_true",
        help="Disable guardrails (useful for Phase 2 baseline debugging).",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    response = run_pipeline(
        args.question,
        settings=settings,
        enable_guardrails=not args.no_guardrails,
    )
    print(json.dumps(response.model_dump(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
