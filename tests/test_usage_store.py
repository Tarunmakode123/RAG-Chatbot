"""Tests for durable per-attempt usage telemetry mapping and persistence."""

from __future__ import annotations

import httpx

from src.rag.config import Settings
from src.rag.usage_store import _db_row, persist_api_usage_records


def test_db_row_maps_generator_usage_and_reconciliation() -> None:
    row = _db_row({
        "request_id": "req-1",
        "user_id": "user-hash",
        "model": "gemini-2.5-flash",
        "api_call_type": "generator",
        "attempt_number": 2,
        "request_status": "error",
        "normalized_tokens": {
            "prompt_tokens": 100,
            "output_tokens": 20,
            "reasoning_tokens": 5,
            "total_tokens": 125,
            "tool_use_prompt_tokens": None,
            "cached_content_tokens": None,
        },
        "raw_usage_metadata": {"prompt_token_count": 100},
    })
    assert row["request_id"] == "req-1"
    assert row["attempt_number"] == 2
    assert row["request_status"] == "error"
    assert row["locally_calculated_total_tokens"] == 125
    assert row["reconciliation_diff"] == 0
    assert row["reconciliation_status"] == "matched"


def test_db_row_keeps_missing_reasoning_as_null() -> None:
    row = _db_row({
        "request_id": "req-2",
        "model": "gemini-2.5-flash",
        "api_call_type": "generator",
        "normalized_tokens": {
            "prompt_tokens": 100,
            "output_tokens": 20,
            "reasoning_tokens": None,
            "total_tokens": 120,
        },
    })
    assert row["reasoning_tokens"] is None
    assert row["locally_calculated_total_tokens"] is None
    assert row["reconciliation_status"] == "incomplete_metadata"


def test_db_row_maps_embedding_usage() -> None:
    row = _db_row({
        "request_id": "req-3",
        "model": "gemini-embedding-001",
        "api_call_type": "embedding",
        "normalized_tokens": {
            "embedding_tokens": 14,
            "token_source": "gemini_count_tokens",
        },
        "embedding_raw_usage_metadata": {"prompt_token_count": 14},
    })
    assert row["embedding_tokens"] == 14
    assert row["token_source"] == "gemini_count_tokens"
    assert row["raw_usage_metadata"] == {"prompt_token_count": 14}
    assert row["reconciliation_status"] == "not_applicable"


def test_persist_upserts_records_to_supabase() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    settings = Settings(
        _env_file=None,
        SUPABASE_URL="https://example.supabase.co",
        SUPABASE_SERVICE_ROLE_KEY="server-secret",
    )
    count = persist_api_usage_records(
        [{
            "request_id": "req-4",
            "model": "gemini-embedding-001",
            "api_call_type": "embedding",
            "normalized_tokens": {"embedding_tokens": 7, "token_source": "gemini_count_tokens"},
        }],
        settings=settings,
        http_client=client,
    )
    assert count == 1
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/rest/v1/api_usage_records"
    assert "on_conflict=provider%2Crequest_id%2Capi_call_type%2Cattempt_number" in str(requests[0].url)
