from __future__ import annotations;

from fastapi.testclient import TestClient;

from api.index import create_app;
from src.rag.admin_auth import authenticate_admin, create_admin_session, verify_admin_session;
from src.rag.config import Settings;
from src.rag.quota import TokenQuotaManager;


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        ADMIN_EMAIL="owner@example.com",
        ADMIN_PASSWORD="a-long-test-password",
        ADMIN_SESSION_SECRET="test-session-secret-that-is-long-enough-123456",
        GOOGLE_API_KEY="test-key",
        GEMINI_MODEL="test-model",
        GEMINI_EMBED_MODEL="test-embed-model",
        PINECONE_API_KEY="test-pinecone-key",
        PINECONE_INDEX_HOST="https://example-index.svc.pinecone.io",
    )


def test_admin_password_authentication_and_signed_session() -> None:
    settings = _settings()
    assert authenticate_admin("OWNER@example.com", "a-long-test-password", settings)
    assert not authenticate_admin("owner@example.com", "wrong-password", settings)
    token = create_admin_session("owner@example.com", settings)
    assert verify_admin_session(token, settings)["sub"] == "owner@example.com"
    assert verify_admin_session(token + "tampered", settings) is None


def test_analytics_metrics_requires_admin_session() -> None:
    app = create_app(_settings())
    client = TestClient(app)
    assert client.get("/api/metrics").status_code == 401
    login = client.post("/api/admin/login", json={"email": "owner@example.com", "password": "a-long-test-password"})
    assert login.status_code == 200
    assert "brightwave_admin_session" in login.headers.get("set-cookie", "")
    assert client.get("/api/admin/session").status_code == 200


def test_admin_login_rejects_invalid_credentials() -> None:
    client = TestClient(create_app(_settings()))
    response = client.post("/api/admin/login", json={"email": "owner@example.com", "password": "incorrect"})
    assert response.status_code == 401


def test_quota_manager_supports_user_specific_limit() -> None:
    manager = TokenQuotaManager(daily_limit_tokens=15000)
    status = manager.check_available("user-a", limit_tokens=2500)
    assert status.limit_tokens == 2500
    assert status.remaining_tokens == 2500
    assert status.allowed
