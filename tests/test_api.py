"""Integration and contract tests for the FastAPI endpoints, security limits, and LangSmith PII scrubbing."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from api.index import create_app
from src.rag.config import Settings
from src.rag.retriever import PineconeRetriever


def _test_settings(**overrides: object) -> Settings:
    defaults = {
        "_env_file": None,
        "GOOGLE_API_KEY": "test-google-key",
        "GEMINI_MODEL": "test-gemini-model",
        "GEMINI_EMBED_MODEL": "test-embed-model",
        "PINECONE_API_KEY": "pc-test-key",
        "PINECONE_INDEX_HOST": "https://example-index.svc.pinecone.io",
        "SIMILARITY_THRESHOLD": 0.4,
        "ALLOWED_ORIGINS": "https://brightwave.vercel.app",
        "RATE_LIMIT_PER_MINUTE": 5,
        "MAX_REQUEST_BYTES": 2048,
        "LANGSMITH_TRACING": False,
        "ENABLE_SEMANTIC_CACHE": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _test_retriever() -> PineconeRetriever:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/describe_index_stats":
            return httpx.Response(
                200,
                json={"namespaces": {"brightwave-policies": {"vectorCount": 1}}},
            )
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "id": "Brightwave_HR_Policy_Handbook.pdf::p2::c0",
                        "score": 0.92,
                        "metadata": {
                            "source_file": "Brightwave_HR_Policy_Handbook.pdf",
                            "page": 2,
                            "text": "Employees receive 20 days of annual leave.",
                        },
                    }
                ]
            },
        )

    return PineconeRetriever(
        pinecone_api_key="pc-test-key",
        index_host="https://example-index.svc.pinecone.io",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _fake_genai() -> SimpleNamespace:
    class FakeModels:
        def embed_content(self, **kwargs: object) -> object:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])

        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "answer": "Annual leave is 20 days [Brightwave_HR_Policy_Handbook.pdf p.2].",
                        "found_in_context": True,
                    }
                )
            )

    return SimpleNamespace(models=FakeModels())


def test_health_endpoint() -> None:
    app = create_app(_test_settings())
    app.state.retriever_override = _test_retriever()
    client = TestClient(app)

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["index_loaded"] is True
    assert body["total_chunks"] == 1


def test_chat_endpoint_returns_answer_and_sources() -> None:
    app = create_app(_test_settings())
    app.state.retriever_override = _test_retriever()
    app.state.genai_client_override = _fake_genai()
    client = TestClient(app)

    res = client.post(
        "/api/chat",
        json={"question": "How many days of annual leave do employees get?", "history": []},
    )
    assert res.status_code == 200
    data = res.json()
    assert "20 days" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["file"] == "Brightwave_HR_Policy_Handbook.pdf"
    assert data["latency_ms"] >= 0


def test_cors_restricts_origins() -> None:
    app = create_app(_test_settings(ALLOWED_ORIGINS="https://brightwave.vercel.app"))
    app.state.retriever_override = _test_retriever()
    client = TestClient(app)

    allowed = client.get("/api/health", headers={"Origin": "https://brightwave.vercel.app"})
    assert allowed.headers.get("access-control-allow-origin") == "https://brightwave.vercel.app"

    blocked = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers


def test_request_size_limit_returns_413() -> None:
    app = create_app(_test_settings(MAX_REQUEST_BYTES=1024))
    client = TestClient(app)

    res = client.post("/api/chat", json={"question": "x" * 1500, "history": []})
    assert res.status_code == 413


def test_rate_limiting_returns_429() -> None:
    app = create_app(_test_settings(RATE_LIMIT_PER_MINUTE=2))
    app.state.retriever_override = _test_retriever()
    app.state.genai_client_override = _fake_genai()
    client = TestClient(app)

    assert client.post("/api/chat", json={"question": "Annual leave?"}).status_code == 200
    assert client.post("/api/chat", json={"question": "Annual leave?"}).status_code == 200
    third = client.post("/api/chat", json={"question": "Annual leave?"})
    assert third.status_code == 429
    assert "Retry-After" in third.headers


def test_unhandled_error_returns_calm_json_without_traceback() -> None:
    app = create_app(_test_settings())
    app.state.retriever_override = _test_retriever()

    class BrokenModels:
        def embed_content(self, **kwargs: object) -> object:
            raise RuntimeError("secret-internal-failure-token")

    app.state.genai_client_override = SimpleNamespace(models=BrokenModels())
    client = TestClient(app, raise_server_exceptions=False)

    res = client.post("/api/chat", json={"question": "Annual leave?"})
    assert res.status_code == 500
    assert "secret-internal-failure-token" not in res.text
    assert "Traceback" not in res.text


def test_feedback_endpoint_submits_to_langsmith(monkeypatch) -> None:
    submitted: list[dict[str, object]] = []

    def fake_submit(*, run_id: str, score: int, comment: str | None, settings: Settings) -> bool:
        submitted.append({"run_id": run_id, "score": score, "comment": comment})
        return True

    monkeypatch.setattr("api.index.submit_langsmith_feedback", fake_submit)
    app = create_app(_test_settings())
    client = TestClient(app)

    res = client.post(
        "/api/feedback",
        json={"run_id": "run-abc-123", "score": 1, "comment": "Helpful answer"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "recorded"
    assert submitted == [{"run_id": "run-abc-123", "score": 1, "comment": "Helpful answer"}]


def test_langsmith_trace_receives_no_raw_pii(monkeypatch) -> None:
    from langsmith import Client

    from src.rag.graph import run_pipeline
    from src.rag.logging_utils import sanitize_langsmith_payload

    captured_runs: list[dict[str, object]] = []
    real_ls = Client(
        api_key="ls-test-key",
        auto_batch_tracing=False,
        anonymizer=sanitize_langsmith_payload,
        hide_inputs=sanitize_langsmith_payload,
        hide_outputs=sanitize_langsmith_payload,
    )
    monkeypatch.setattr(Client, "create_run", lambda self, **kw: captured_runs.append(kw))
    monkeypatch.setattr(Client, "update_run", lambda self, *a, **kw: captured_runs.append({"a": a, "kw": kw}))
    monkeypatch.setattr(Client, "multipart_ingest", lambda self, *a, **kw: captured_runs.append({"a": a, "kw": kw}))
    monkeypatch.setattr(Client, "flush", lambda self: None)
    monkeypatch.setattr("src.rag.graph.get_langsmith_client", lambda cfg: real_ls)

    raw_aadhaar = "9876 5432 1098"
    raw_phone = "+91 9876543210"
    res = run_pipeline(
        f"My Aadhaar is {raw_aadhaar} and phone is {raw_phone}. What is the annual leave policy?",
        settings=_test_settings(LANGSMITH_TRACING=True, LANGSMITH_API_KEY="ls-test-key"),
        retriever=_test_retriever(),
        genai_client=_fake_genai(),  # type: ignore[arg-type]
    )

    assert "pii_redacted" in res.flags
    assert len(captured_runs) > 0
    serialized_traces = json.dumps(captured_runs, default=str)
    assert raw_aadhaar not in serialized_traces
    assert "9876543210" not in serialized_traces



def test_langsmith_feedback_includes_project_session_id(monkeypatch) -> None:
    from types import SimpleNamespace

    from src.rag import logging_utils

    captured: dict[str, object] = {}

    class FakeClient:
        def create_feedback(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(id="feedback-123")

    monkeypatch.setattr(logging_utils, "get_langsmith_client", lambda settings=None: FakeClient())
    monkeypatch.setattr(logging_utils, "get_langsmith_project_id", lambda settings=None: "project-uuid-123")
    monkeypatch.setattr(logging_utils, "flush_langsmith", lambda client=None: None)

    result = logging_utils.create_langsmith_run_feedback(
        run_id="run-abc",
        key="user_thumbs",
        score=1,
        comment="Helpful",
        settings=_test_settings(LANGSMITH_API_KEY="test-langsmith-key"),
    )

    assert result is True
    assert captured["run_id"] == "run-abc"
    assert captured["session_id"] == "project-uuid-123"
    assert captured["key"] == "user_thumbs"
    assert captured["score"] == 1


def test_langsmith_feedback_returns_false_when_write_fails(monkeypatch) -> None:
    from src.rag import logging_utils

    class BrokenClient:
        def create_feedback(self, **kwargs: object) -> None:
            raise RuntimeError("write failed")

    monkeypatch.setattr(logging_utils, "get_langsmith_client", lambda settings=None: BrokenClient())
    monkeypatch.setattr(logging_utils, "get_langsmith_project_id", lambda settings=None: "project-uuid-123")

    assert logging_utils.create_langsmith_run_feedback(
        run_id="run-abc",
        key="user_thumbs",
        score=0,
        settings=_test_settings(LANGSMITH_API_KEY="test-langsmith-key"),
    ) is False
