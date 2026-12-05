"""Security and contract tests for document-management routes."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from api.index import create_app
from src.rag.config import Settings
from src.rag.documents_api import _valid_session


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "GOOGLE_API_KEY": "test-google-key",
        "GEMINI_MODEL": "test-gemini-model",
        "GEMINI_EMBED_MODEL": "test-embed-model",
        "DOCUMENTS_ADMIN_KEY": "test-admin-secret-with-enough-entropy",
        "APP_ENV": "dev",
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def test_document_routes_require_admin_session() -> None:
    client = TestClient(create_app(_settings()))
    response = client.get("/api/documents")
    assert response.status_code == 401


def test_admin_session_sets_http_only_cookie_and_allows_route() -> None:
    client = TestClient(create_app(_settings()))
    login = client.post(
        "/api/documents/session",
        json={"admin_key": "test-admin-secret-with-enough-entropy"},
    )
    assert login.status_code == 200
    cookie = login.cookies.get("rag_documents_admin")
    assert cookie
    assert "httponly" in login.headers.get("set-cookie", "").lower()

    # The session passes authentication; the route then reports missing Supabase config.
    response = client.get("/api/documents")
    assert response.status_code == 503
    assert response.json()["detail"] == "Document storage is not configured."


def test_invalid_admin_key_does_not_create_session() -> None:
    client = TestClient(create_app(_settings()))
    response = client.post("/api/documents/session", json={"admin_key": "wrong"})
    assert response.status_code == 401
    assert "rag_documents_admin" not in response.cookies


def test_admin_session_expiry_and_signature_validation() -> None:
    secret = "unit-test-secret"
    expired = f"{int(time.time()) - 1}.invalid"
    assert not _valid_session(expired, secret)
    assert not _valid_session(None, secret)
    assert not _valid_session("not-a-cookie", secret)
