"""
tests/test_pipeline.py
========================
Automated tests covering routing, RAG retrieval, the offline LLM fallback,
handler side-effects (escalation flags, feature-request logging), and the
FastAPI endpoints via TestClient (no live server needed).

Run with: pytest tests/ -v
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    from main import app
    return TestClient(app)


class TestRouter:
    def test_billing_inquiry_routes_correctly(self):
        from router import InquiryRouter
        router = InquiryRouter()
        result = router.classify("I was charged twice, can I get a refund")
        assert result.category == "billing"

    def test_technical_inquiry_routes_correctly(self):
        from router import InquiryRouter
        router = InquiryRouter()
        result = router.classify("the app crashes on startup every time")
        assert result.category == "technical"

    def test_feature_request_routes_correctly(self):
        from router import InquiryRouter
        router = InquiryRouter()
        result = router.classify("please add a dark mode option")
        assert result.category == "feature_request"

    def test_all_scores_sum_of_categories_present(self):
        from router import InquiryRouter, CATEGORIES
        router = InquiryRouter()
        result = router.classify("hello")
        assert set(result.all_scores.keys()) == set(CATEGORIES)


class TestRAGSystem:
    def test_retrieves_relevant_billing_doc(self):
        from rag_system import RAGSystem
        rag = RAGSystem()
        docs = rag.retrieve("why was I charged twice", category_filter="billing")
        assert len(docs) > 0
        assert "charge" in docs[0].page_content.lower() or "billing" in docs[0].metadata["category"]

    def test_category_filter_is_respected(self):
        from rag_system import RAGSystem
        rag = RAGSystem()
        docs = rag.retrieve("problem", category_filter="technical")
        for d in docs:
            assert d.metadata["category"] == "technical"


class TestLLMClient:
    def test_offline_fallback_used_without_api_key(self):
        from llm_client import GeminiClient
        client = GeminiClient(api_key=None)
        assert client.is_live is False

    def test_offline_response_grounded_in_context(self):
        from llm_client import GeminiClient
        client = GeminiClient(api_key=None)
        context = "Q: Test question?\nA: This is the specific test answer."
        response = client.generate("test question", context, category="general")
        assert "specific test answer" in response.text
        assert response.used_live_model is False

    def test_empty_context_gives_honest_fallback(self):
        from llm_client import GeminiClient
        client = GeminiClient(api_key=None)
        response = client.generate("something obscure", "", category="general")
        assert "logged" in response.text.lower() or "human agent" in response.text.lower()


class TestHandlers:
    def test_feature_request_gets_logged(self, tmp_path, monkeypatch):
        import logging_utils
        monkeypatch.setattr(logging_utils, "LOG_DIR", str(tmp_path))
        monkeypatch.setattr(logging_utils, "FEATURE_REQUEST_LOG", str(tmp_path / "fr.csv"))

        from router import InquiryRouter
        from rag_system import RAGSystem
        from llm_client import GeminiClient
        from handlers import HandlerRegistry

        router = InquiryRouter()
        registry = HandlerRegistry(RAGSystem(), GeminiClient(api_key=None))

        text = "can you please add calendar integration"
        routing = router.classify(text)
        result = registry.handle(text, routing)

        assert result.category == "feature_request"
        assert result.logged is True
        logged = logging_utils.read_feature_requests()
        assert any(r["raw_text"] == text for r in logged)

    def test_billing_refund_triggers_escalation(self):
        from router import InquiryRouter
        from rag_system import RAGSystem
        from llm_client import GeminiClient
        from handlers import HandlerRegistry

        router = InquiryRouter()
        registry = HandlerRegistry(RAGSystem(), GeminiClient(api_key=None))

        text = "I want a refund for last month's charge"
        routing = router.classify(text)
        result = registry.handle(text, routing)

        assert result.category == "billing"
        assert result.escalation_suggested is True


class TestAPI:
    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_inquiry_endpoint_billing(self, client):
        resp = client.post("/inquiry", json={"text": "I was charged twice this month"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] == "billing"
        assert "inquiry_id" in body

    def test_inquiry_endpoint_rejects_empty_text(self, client):
        resp = client.post("/inquiry", json={"text": ""})
        assert resp.status_code == 422  # pydantic min_length validation

    def test_feature_requests_endpoint_returns_list(self, client):
        resp = client.get("/feature-requests")
        assert resp.status_code == 200
        assert "feature_requests" in resp.json()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
