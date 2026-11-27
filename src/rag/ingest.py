"""PDF extraction, per-page recursive chunking, and offline embedding ingestion."""

from __future__ import annotations

import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from src.rag.models import (
    DocumentChunk,
    IndexedChunk,
    IndexMetadata,
    PageText,
    VectorIndex,
)

if TYPE_CHECKING:
    from google import genai

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


def clean_page_text(raw_text: str) -> str:
    """Normalize line endings and collapse excessive blank lines while preserving paragraphs."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _hard_slice(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Slice an unbreakable string into overlapping character windows."""
    step = chunk_size - chunk_overlap
    slices: list[str] = []
    start = 0
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            slices.append(piece)
        if start + chunk_size >= len(text):
            break
        start += step
    return slices


def _merge_splits(
    splits: list[str],
    separator: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Merge small text segments into chunks up to chunk_size, retaining chunk_overlap."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    sep_len = len(separator)

    for raw_part in splits:
        part = raw_part.strip()
        if not part:
            continue
        part_len = len(part)
        added_len = part_len + (sep_len if current_parts else 0)

        if current_parts and current_len + added_len > chunk_size:
            chunk = separator.join(current_parts).strip()
            if chunk:
                chunks.append(chunk)

            # Drop leading segments until remaining overlap fits and leaves room for `part`.
            while current_parts and (
                current_len > chunk_overlap
                or current_len + sep_len + part_len > chunk_size
            ):
                removed = current_parts.pop(0)
                current_len -= len(removed) + (sep_len if current_parts else 0)

        if not current_parts and part_len > chunk_size:
            chunks.extend(_hard_slice(part, chunk_size, chunk_overlap))
            current_len = 0
            continue

        current_parts.append(part)
        current_len = len(separator.join(current_parts))

    if current_parts:
        chunk = separator.join(current_parts).strip()
        if chunk:
            chunks.append(chunk)

    return chunks


def recursive_character_split(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    separators: tuple[str, ...] = DEFAULT_SEPARATORS,
) -> list[str]:
    """Split text recursively along semantic boundaries with character overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_page_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    separator = ""
    remaining_separators: tuple[str, ...] = ()
    for idx, candidate in enumerate(separators):
        if candidate == "" or candidate in cleaned:
            separator = candidate
            remaining_separators = separators[idx + 1 :]
            break

    if separator == "":
        return _hard_slice(cleaned, chunk_size, chunk_overlap)

    raw_splits = cleaned.split(separator)
    good_splits: list[str] = []
    final_chunks: list[str] = []

    for piece in raw_splits:
        stripped = piece.strip()
        if not stripped:
            continue
        if len(stripped) <= chunk_size:
            good_splits.append(stripped)
        else:
            if good_splits:
                final_chunks.extend(
                    _merge_splits(good_splits, separator, chunk_size, chunk_overlap)
                )
                good_splits = []
            if remaining_separators:
                final_chunks.extend(
                    recursive_character_split(
                        stripped,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        separators=remaining_separators,
                    )
                )
            else:
                final_chunks.extend(_hard_slice(stripped, chunk_size, chunk_overlap))

    if good_splits:
        final_chunks.extend(_merge_splits(good_splits, separator, chunk_size, chunk_overlap))

    return final_chunks


def extract_pages_from_pdf(pdf_path: Path) -> list[PageText]:
    """Extract cleaned text per 1-based page from a PDF file."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[PageText] = []
    try:
        import fitz  # PyMuPDF

        with fitz.open(str(pdf_path)) as doc:
            for page_num, page in enumerate(doc, start=1):
                cleaned = clean_page_text(page.get_text("text"))
                if cleaned:
                    pages.append(
                        PageText(source_file=pdf_path.name, page=page_num, text=cleaned)
                    )
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        for page_num, page in enumerate(reader.pages, start=1):
            cleaned = clean_page_text(page.extract_text() or "")
            if cleaned:
                pages.append(
                    PageText(source_file=pdf_path.name, page=page_num, text=cleaned)
                )

    return pages


def extract_pages_from_directory(docs_dir: Path) -> list[PageText]:
    """Extract pages from all PDF files in docs_dir in deterministic filename order."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    pdf_files = sorted(docs_dir.glob("*.pdf"), key=lambda path: path.name.lower())
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {docs_dir}")

    all_pages: list[PageText] = []
    for pdf_path in pdf_files:
        all_pages.extend(extract_pages_from_pdf(pdf_path))
    return all_pages


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Split each PDF page independently into chunks while preserving source file and page."""
    chunks: list[DocumentChunk] = []
    for page_obj in pages:
        splits = recursive_character_split(
            page_obj.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, chunk_text in enumerate(splits):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{page_obj.source_file}::p{page_obj.page}::c{idx}",
                    source_file=page_obj.source_file,
                    page=page_obj.page,
                    chunk_index=idx,
                    text=chunk_text,
                )
            )
    return chunks


def embed_texts(
    texts: list[str],
    api_key: str,
    model: str,
    *,
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 50,
    max_retries: int = 3,
    client: genai.Client | None = None,
) -> list[list[float]]:
    """Compute embeddings in batches using the google-genai SDK with exponential backoff."""
    if not texts:
        return []

    if client is None:
        from google import genai as google_genai

        client = google_genai.Client(api_key=api_key)

    from google.genai import types

    all_embeddings: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                response = client.models.embed_content(
                    model=model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors = [list(item.values or []) for item in (response.embeddings or [])]
                if len(vectors) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings from Gemini, got {len(vectors)}."
                    )
                all_embeddings.extend(vectors)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - retry transient API errors
                last_error = exc
                if attempt < max_retries - 1:
                    sleep_seconds = 2**attempt
                    logger.warning(
                        "Embedding batch failed (attempt %d/%d): %s. Retrying in %ds.",
                        attempt + 1,
                        max_retries,
                        exc,
                        sleep_seconds,
                    )
                    time.sleep(sleep_seconds)

        if last_error is not None:
            raise last_error

    return all_embeddings


def build_index(
    docs_dir: Path,
    api_key: str,
    embed_model: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    batch_size: int = 50,
) -> VectorIndex:
    """Run full ingestion: PDFs -> pages -> chunks -> Gemini embeddings -> VectorIndex."""
    pages = extract_pages_from_directory(docs_dir)
    doc_chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embed_texts(
        [chunk.text for chunk in doc_chunks],
        api_key=api_key,
        model=embed_model,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=batch_size,
    )

    indexed_chunks = [
        IndexedChunk(**chunk.model_dump(), embedding=vector)
        for chunk, vector in zip(doc_chunks, embeddings, strict=True)
    ]
    source_files = sorted({chunk.source_file for chunk in indexed_chunks})
    metadata = IndexMetadata(
        embed_model=embed_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        total_chunks=len(indexed_chunks),
        source_files=source_files,
        created_at=datetime.now(UTC).isoformat(),
    )
    return VectorIndex(metadata=metadata, chunks=indexed_chunks)


def save_index(index: VectorIndex, output_path: Path) -> None:
    """Serialize VectorIndex as compact JSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(index.model_dump_json(indent=2), encoding="utf-8")
