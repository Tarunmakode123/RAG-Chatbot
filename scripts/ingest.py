"""CLI script to ingest policy PDFs, embed chunks with Gemini, and upsert into Pinecone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.config import get_settings  # noqa: E402
from src.rag.ingest import (  # noqa: E402
    chunk_pages,
    extract_pages_from_directory,
    ingest_to_pinecone,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for PDF ingestion and Pinecone namespace uploads."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Ingest Brightwave policy PDFs into Pinecone Serverless."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=settings.docs_dir,
        help="Directory containing policy PDF files (default: data/docs).",
    )
    parser.add_argument(
        "--namespace",
        default=settings.pinecone_namespace,
        help="Target Pinecone namespace for single-size ingestion.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.chunk_size,
        help="Chunk size in characters (default: 800).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=settings.chunk_overlap,
        help="Character overlap between chunks (default: 150).",
    )
    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Optional list of chunk sizes (e.g. 400 800 1200) to upsert into "
            "Pinecone namespaces chunk-<size> for retrieval quality comparison."
        ),
    )
    parser.add_argument(
        "--namespace-prefix",
        default="chunk",
        help="Prefix for --chunk-sizes namespaces; use a unique prefix to isolate experiments.",
    )
    parser.add_argument(
        "--clear-namespace",
        action="store_true",
        help="Delete existing vectors in the target Pinecone namespace before upserting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract PDFs and chunk pages without calling Gemini or Pinecone.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute ingestion pipeline and print summary diagnostics."""
    args = parse_args(argv)
    settings = get_settings()
    sizes = args.chunk_sizes or [args.chunk_size]

    try:
        pages = extract_pages_from_directory(args.docs_dir)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Extracted {len(pages)} non-empty pages from {args.docs_dir}.")

    if args.dry_run:
        for size in sizes:
            overlap = (
                min(args.chunk_overlap, max(0, size // 4))
                if size <= args.chunk_overlap
                else args.chunk_overlap
            )
            chunks = chunk_pages(pages, chunk_size=size, chunk_overlap=overlap)
            lengths = [len(chunk.text) for chunk in chunks]
            avg_len = round(sum(lengths) / len(lengths), 1) if lengths else 0.0
            print(
                f"[dry-run] chunk_size={size}, overlap={overlap}: "
                f"{len(chunks)} chunks (min={min(lengths, default=0)}, "
                f"avg={avg_len}, max={max(lengths, default=0)})"
            )
        return 0

    try:
        api_key = settings.require_api_key()
        embed_model = settings.require_embed_model()
        pc_key, pc_host = settings.require_pinecone_config()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    for size in sizes:
        overlap = (
            min(args.chunk_overlap, max(0, size // 4))
            if size <= args.chunk_overlap
            else args.chunk_overlap
        )
        target_ns = f"{args.namespace_prefix}-{size}" if args.chunk_sizes else args.namespace
        summary = ingest_to_pinecone(
            args.docs_dir,
            api_key=api_key,
            embed_model=embed_model,
            pinecone_api_key=pc_key,
            pinecone_index_host=pc_host,
            namespace=target_ns,
            chunk_size=size,
            chunk_overlap=overlap,
            clear_namespace=args.clear_namespace,
        )
        print(
            f"Upserted {summary['upserted']} chunks (dim={summary['embedding_dimension']}, "
            f"chunk_size={size}) -> Pinecone namespace '{target_ns}'"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
