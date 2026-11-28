"""Unit tests for Phase 1 config, PDF page extraction, and recursive chunking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from src.rag.config import Settings
from src.rag.ingest import (
    chunk_pages,
    clean_page_text,
    embed_texts,
    extract_pages_from_directory,
    extract_pages_from_pdf,
    recursive_character_split,
)
from src.rag.models import PageText


def _create_sample_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a real multi-page PDF on disk using PyMuPDF for ingestion tests."""
    doc = fitz.open()
    for text in page_texts:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


def test_recursive_character_split_respects_size_and_overlap() -> None:
    paragraphs = [
        "Paragraph one describes annual leave policy and carryover limits for full-time staff.",
        "Paragraph two describes parental leave, bereavement leave, and approval workflows.",
        "Paragraph three outlines remote work eligibility and core collaboration hours.",
    ]
    text = "\n\n".join(paragraphs)

    chunks = recursive_character_split(text, chunk_size=140, chunk_overlap=30)

    assert len(chunks) >= 2
    assert all(len(chunk) <= 140 for chunk in chunks)
    assert all(chunk.strip() == chunk and len(chunk) > 0 for chunk in chunks)


def test_recursive_character_split_preserves_overlap_between_adjacent_chunks() -> None:
    sentences = [f"Policy sentence number {i} applies to all employees." for i in range(1, 10)]
    text = "\n".join(sentences)

    chunks = recursive_character_split(text, chunk_size=160, chunk_overlap=50)

    assert len(chunks) > 2
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        # The next chunk should share trailing words/lines from the previous chunk.
        prev_tail_word = prev_chunk.splitlines()[-1]
        assert prev_tail_word in next_chunk


def test_recursive_character_split_handles_unbroken_long_string() -> None:
    text = "X" * 250
    chunks = recursive_character_split(text, chunk_size=100, chunk_overlap=20)

    assert [len(c) for c in chunks] == [100, 100, 90]
    assert chunks[0][-20:] == chunks[1][:20]


def test_recursive_character_split_validates_arguments() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        recursive_character_split("hello", chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_character_split("hello", chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="chunk_overlap"):
        recursive_character_split("hello", chunk_size=100, chunk_overlap=-1)

    assert recursive_character_split("   \n\n  ", chunk_size=100, chunk_overlap=20) == []


def test_chunk_pages_keeps_file_and_page_isolated() -> None:
    pages = [
        PageText(
            source_file="Brightwave_HR_Policy_Handbook.pdf",
            page=1,
            text="A" * 120 + "\n\n" + "B" * 120,
        ),
        PageText(
            source_file="Brightwave_HR_Policy_Handbook.pdf",
            page=2,
            text="Page two short policy.",
        ),
    ]

    chunks = chunk_pages(pages, chunk_size=150, chunk_overlap=20, enrich_headers=False)

    page1_chunks = [c for c in chunks if c.page == 1]
    page2_chunks = [c for c in chunks if c.page == 2]

    assert len(page1_chunks) == 2
    assert len(page2_chunks) == 1
    assert page1_chunks[0].chunk_id == "Brightwave_HR_Policy_Handbook.pdf::p1::c0"
    assert page1_chunks[1].chunk_id == "Brightwave_HR_Policy_Handbook.pdf::p1::c1"
    assert page2_chunks[0].chunk_id == "Brightwave_HR_Policy_Handbook.pdf::p2::c0"
    assert all(c.source_file == "Brightwave_HR_Policy_Handbook.pdf" for c in chunks)

    enriched = chunk_pages(
        [
            PageText(
                source_file="HR.pdf",
                page=2,
                text="1. Working Hours\nGrace period is 15 minutes.",
            )
        ],
        chunk_size=300,
        chunk_overlap=20,
        enrich_headers=True,
    )
    assert enriched[0].text.startswith("[HR.pdf p.2 | 1. Working Hours]")


def test_extract_pages_from_pdf_and_directory(tmp_path: Path) -> None:
    hr_pdf = tmp_path / "Brightwave_HR_Policy_Handbook.pdf"
    it_pdf = tmp_path / "Brightwave_IT_Security_Policy.pdf"
    _create_sample_pdf(hr_pdf, ["HR Leave Policy Page 1", "", "HR Benefits Page 3"])
    _create_sample_pdf(it_pdf, ["IT Password Standard Page 1"])

    hr_pages = extract_pages_from_pdf(hr_pdf)
    assert [(p.source_file, p.page) for p in hr_pages] == [
        ("Brightwave_HR_Policy_Handbook.pdf", 1),
        ("Brightwave_HR_Policy_Handbook.pdf", 3),
    ]
    assert "HR Leave Policy Page 1" in hr_pages[0].text

    all_pages = extract_pages_from_directory(tmp_path)
    assert [p.source_file for p in all_pages] == [
        "Brightwave_HR_Policy_Handbook.pdf",
        "Brightwave_HR_Policy_Handbook.pdf",
        "Brightwave_IT_Security_Policy.pdf",
    ]


def test_embed_texts_batches_and_preserves_order() -> None:
    calls: list[dict[str, object]] = []

    class FakeModels:
        def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
            calls.append({"model": model, "contents": list(contents), "config": config})
            embeddings = [
                SimpleNamespace(values=[float(len(text)), 1.0]) for text in contents
            ]
            return SimpleNamespace(embeddings=embeddings)

    fake_client = SimpleNamespace(models=FakeModels())
    vectors = embed_texts(
        ["one", "three", "seven77"],
        api_key="test-key",
        model="test-embed-model",
        batch_size=2,
        client=fake_client,  # type: ignore[arg-type]
    )

    assert len(calls) == 2
    assert calls[0]["contents"] == ["one", "three"]
    assert calls[1]["contents"] == ["seven77"]
    assert vectors == [[3.0, 1.0], [5.0, 1.0], [7.0, 1.0]]


def test_settings_rejects_placeholders() -> None:
    settings = Settings(
        _env_file=None,
        GOOGLE_API_KEY="your-google-api-key-here",
        GEMINI_MODEL="",
        GEMINI_EMBED_MODEL="placeholder-model",
    )
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        settings.require_api_key()
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        settings.require_llm_model()
    with pytest.raises(ValueError, match="GEMINI_EMBED_MODEL"):
        settings.require_embed_model()


def test_clean_page_text_normalizes_whitespace() -> None:
    raw = "Line 1   \r\n\r\n\r\n\r\nLine 2\t \n"
    assert clean_page_text(raw) == "Line 1\n\nLine 2"


def test_build_and_upsert_pinecone_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import httpx

    from scripts import ingest as ingest_cli
    from src.rag import ingest as ingest_mod

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _create_sample_pdf(docs_dir / "HR.pdf", ["Annual leave is 20 days per year."])

    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-123")
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "test-embed-model")
    monkeypatch.setenv("PINECONE_API_KEY", "pc-test-key")
    monkeypatch.setenv("PINECONE_INDEX_HOST", "https://example-index.svc.pinecone.io")
    from src.rag.config import get_settings

    get_settings.cache_clear()

    def fake_embed_texts(
        texts: list[str], api_key: str, model: str, **kwargs: object
    ) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    captured_requests: list[tuple[str, dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((request.url.path, body))
        if request.url.path == "/vectors/upsert":
            return httpx.Response(200, json={"upsertedCount": len(body["vectors"])})
        return httpx.Response(200, json={})

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    orig_ingest = ingest_mod.ingest_to_pinecone

    def patched_ingest(*args: object, **kwargs: object) -> dict[str, object]:
        kwargs["http_client"] = mock_http
        return orig_ingest(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(ingest_cli, "ingest_to_pinecone", patched_ingest)

    exit_code = ingest_cli.main(
        [
            "--docs-dir",
            str(docs_dir),
            "--namespace",
            "brightwave-test",
            "--chunk-size",
            "800",
            "--clear-namespace",
        ]
    )
    assert exit_code == 0
    assert captured_requests[0][0] == "/vectors/delete"
    assert captured_requests[1][0] == "/vectors/upsert"
    upsert_body = captured_requests[1][1]
    assert upsert_body["namespace"] == "brightwave-test"
    vectors = upsert_body["vectors"]
    assert len(vectors) == 1  # type: ignore[arg-type]
    assert vectors[0]["metadata"]["source_file"] == "HR.pdf"  # type: ignore[index]
    assert vectors[0]["metadata"]["page"] == 1  # type: ignore[index]
    get_settings.cache_clear()


def test_ingest_cli_dry_run_multiple_chunk_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import ingest as ingest_cli

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _create_sample_pdf(
        docs_dir / "IT.pdf",
        ["Password length must be at least 14 characters. " * 10],
    )

    exit_code = ingest_cli.main(
        [
            "--docs-dir",
            str(docs_dir),
            "--dry-run",
            "--chunk-sizes",
            "200",
            "400",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "chunk_size=200" in captured.out
    assert "chunk_size=400" in captured.out

