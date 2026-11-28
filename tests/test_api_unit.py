"""Synchronous unit tests for api/index.py route handlers and rate limiter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx

from api.index import SlidingWindowRateLimiter, create_app
from src.rag.config import Settings
from src.rag.models import ChatRequest, FeedbackRequest
from src.rag.retriever import PineconeRetriever


def _settings(**overrides: object) -> Settings:
    defaults = {
        "_env_file": None,
        "GOOGLE_API_KEY": "test-google-key",
        "GEMINI_MODEL": "test-gemini-model",
        "GEMINI_EMBED_MODEL": "test-embed-model",
        "PINECONE_API_KEY": "pc-test-key",
        "PINECONE_INDEX_HOST": "https://example-index.svc.pinecone.io",
        "SIMILARITY_THRESHOLD": 0.4,
        "ALLOWED_ORIGINS": "https://brightwave.vercel.app",
        "RATE_LIMIT_PER_MINUTE": 2,
        "MAX_REQUEST_BYTES": 1024,
        "LANGSMITH_TRACING": False,
        "LANGSMITH_API_KEY": "",
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _retriever() -> PineconeRetriever:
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


def _get_route_fn(app, path: str):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"Route {path} not found")


def test_sliding_window_rate_limiter() -> None:
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    assert limiter.allow("1.2.3.4")[0] is True
    assert limiter.allow("1.2.3.4")[0] is True
    allowed, retry_after = limiter.allow("1.2.3.4")
    assert allowed is False
    assert retry_after >= 1
    assert limiter.allow("5.6.7.8")[0] is True


def test_api_route_handlers_directly() -> None:
    app = create_app(_settings())
    app.state.retriever_override = _retriever()
    app.state.genai_client_override = _fake_genai()

    health_fn = _get_route_fn(app, "/api/health")
    health_data = health_fn()
    assert health_data["status"] == "ok"
    assert health_data["index_loaded"] is True
    assert health_data["total_chunks"] == 1

    chat_fn = _get_route_fn(app, "/api/chat")
    fake_req = SimpleNamespace(headers={"x-user-id": "test-user"}, client=None)
    fake_resp = SimpleNamespace(headers={})
    chat_res = chat_fn(
        ChatRequest(question="How many days of annual leave?"),
        request=fake_req,
        response=fake_resp,
    )
    assert "20 days" in chat_res.answer
    assert chat_res.sources[0].file == "Brightwave_HR_Policy_Handbook.pdf"

    feedback_fn = _get_route_fn(app, "/api/feedback")
    fb_res = feedback_fn(FeedbackRequest(run_id="run-123", score=1, comment="Clear"))
    assert fb_res.run_id == "run-123"
    assert fb_res.score == 1
