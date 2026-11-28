"""PDF extraction, per-page recursive chunking, Gemini embedding, and Pinecone upsert."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from src.rag.models import DocumentChunk, PageText

if TYPE_CHECKING:
    from google import genai

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")
PINECONE_API_VERSION = "2024-07"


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


_SECTION_HEADING_RE = re.compile(r"^(?:\d+\.\s+[A-Z][^\n]{2,80}|[A-Z][A-Za-z &/,-]{3,60}:?)$")


def _extract_page_section_header(page_text: str) -> str:
    """Detect the first numbered or title-like heading on a page for chunk context enrichment."""
    for line in page_text.splitlines()[:8]:
        stripped = line.strip()
        if not stripped or "Page " in stripped or "(fictional)" in stripped:
            continue
        if _SECTION_HEADING_RE.match(stripped):
            return stripped
    return ""


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    *,
    enrich_headers: bool = True,
) -> list[DocumentChunk]:
    """Split each PDF page independently into chunks while preserving source file, page, and section."""
    chunks: list[DocumentChunk] = []
    for page_obj in pages:
        section_header = _extract_page_section_header(page_obj.text) if enrich_headers else ""
        prefix = f"[{page_obj.source_file} p.{page_obj.page}"
        if section_header:
            prefix += f" | {section_header}"
        prefix += "]\n"

        effective_size = max(100, chunk_size - (len(prefix) if enrich_headers else 0))
        effective_overlap = min(chunk_overlap, max(0, effective_size - 1))
        splits = recursive_character_split(
            page_obj.text,
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
        )
        for idx, chunk_text in enumerate(splits):
            enriched_text = f"{prefix}{chunk_text}" if enrich_headers and not chunk_text.startswith("[") else chunk_text
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{page_obj.source_file}::p{page_obj.page}::c{idx}",
                    source_file=page_obj.source_file,
                    page=page_obj.page,
                    chunk_index=idx,
                    text=enriched_text,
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


def delete_pinecone_namespace(
    *,
    pinecone_api_key: str,
    index_host: str,
    namespace: str,
    http_client: httpx.Client | None = None,
) -> None:
    """Clear all vectors in a Pinecone namespace before re-ingesting (ignores missing namespace 404)."""
    host = index_host.strip().rstrip("/")
    if not host.startswith("https://"):
        host = f"https://{host}"
    client = http_client or httpx.Client(timeout=30.0)
    resp = client.post(
        f"{host}/vectors/delete",
        headers={
            "Api-Key": pinecone_api_key,
            "Content-Type": "application/json",
            "X-Pinecone-API-Version": PINECONE_API_VERSION,
        },
        json={"deleteAll": True, "namespace": namespace},
    )
    if resp.status_code != 404:
        resp.raise_for_status()


def upsert_to_pinecone(
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
    *,
    pinecone_api_key: str,
    index_host: str,
    namespace: str = "brightwave-policies",
    batch_size: int = 50,
    http_client: httpx.Client | None = None,
) -> int:
    """Upsert chunk vectors and metadata to Pinecone via REST API."""
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings lengths must match.")

    host = index_host.strip().rstrip("/")
    if not host.startswith("https://"):
        host = f"https://{host}"

    client = http_client or httpx.Client(timeout=30.0)
    headers = {
        "Api-Key": pinecone_api_key,
        "Content-Type": "application/json",
        "X-Pinecone-API-Version": PINECONE_API_VERSION,
    }

    total_upserted = 0
    for start in range(0, len(chunks), batch_size):
        chunk_batch = chunks[start : start + batch_size]
        vec_batch = embeddings[start : start + batch_size]
        vectors_payload: list[dict[str, Any]] = []
        for chunk, vec in zip(chunk_batch, vec_batch, strict=True):
            vectors_payload.append(
                {
                    "id": chunk.chunk_id,
                    "values": vec,
                    "metadata": {
                        "chunk_id": chunk.chunk_id,
                        "source_file": chunk.source_file,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                }
            )

        body: dict[str, Any] = {"vectors": vectors_payload}
        if namespace:
            body["namespace"] = namespace

        resp = client.post(f"{host}/vectors/upsert", headers=headers, json=body)
        resp.raise_for_status()
        total_upserted += int(resp.json().get("upsertedCount", len(vectors_payload)))

    return total_upserted


def ingest_to_pinecone(
    docs_dir: Path,
    *,
    api_key: str,
    embed_model: str,
    pinecone_api_key: str,
    pinecone_index_host: str,
    namespace: str = "brightwave-policies",
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    clear_namespace: bool = False,
    batch_size: int = 50,
    genai_client: genai.Client | None = None,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Run full ingestion: PDFs -> pages -> chunks -> Gemini embeddings -> Pinecone upsert."""
    pages = extract_pages_from_directory(docs_dir)
    doc_chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = embed_texts(
        [chunk.text for chunk in doc_chunks],
        api_key=api_key,
        model=embed_model,
        task_type="RETRIEVAL_DOCUMENT",
        batch_size=batch_size,
        client=genai_client,
    )

    if clear_namespace and namespace:
        delete_pinecone_namespace(
            pinecone_api_key=pinecone_api_key,
            index_host=pinecone_index_host,
            namespace=namespace,
            http_client=http_client,
        )

    upserted = upsert_to_pinecone(
        doc_chunks,
        embeddings,
        pinecone_api_key=pinecone_api_key,
        index_host=pinecone_index_host,
        namespace=namespace,
        batch_size=batch_size,
        http_client=http_client,
    )

    return {
        "namespace": namespace,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "pages": len(pages),
        "chunks": len(doc_chunks),
        "embedding_dimension": len(embeddings[0]) if embeddings else 0,
        "upserted": upserted,
        "source_files": sorted({c.source_file for c in doc_chunks}),
    }
