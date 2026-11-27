"""Upload eval/golden_dataset.json to LangSmith as a dataset for trace alignment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import load_golden_dataset  # noqa: E402
from src.rag.config import get_settings  # noqa: E402
from src.rag.logging_utils import get_langsmith_client  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Create or update a LangSmith dataset from eval/golden_dataset.json."""
    parser = argparse.ArgumentParser(description="Upload golden dataset to LangSmith.")
    parser.add_argument("--dataset", type=Path, default=Path("eval/golden_dataset.json"))
    parser.add_argument("--name", default="brightwave-golden-dataset")
    args = parser.parse_args(argv)

    settings = get_settings()
    client = get_langsmith_client(settings)
    if client is None:
        print("LANGSMITH_API_KEY is not configured.", file=sys.stderr)
        return 1

    items = load_golden_dataset(args.dataset)
    if client.has_dataset(dataset_name=args.name):
        dataset = client.read_dataset(dataset_name=args.name)
    else:
        dataset = client.create_dataset(
            dataset_name=args.name,
            description="Brightwave Help Assistant golden evaluation dataset (fictional demo).",
        )

    inputs = [{"question": item["question"], "category": item.get("category", "unknown")} for item in items]
    outputs = [
        {
            "expected_answer": item.get("expected_answer", ""),
            "sources": item.get("sources", []),
        }
        for item in items
    ]
    client.create_examples(inputs=inputs, outputs=outputs, dataset_id=dataset.id)
    print(f"Uploaded {len(items)} examples to LangSmith dataset '{args.name}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
