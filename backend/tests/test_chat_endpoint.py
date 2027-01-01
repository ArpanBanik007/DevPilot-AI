import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from app.api.v1.endpoints.chat import chat
from app.api.v1.router import api_router
from app.llm.response_generator import LLMProviderError
from app.retrieval.errors import RetrievalServiceError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatServiceError


def run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked endpoint coroutine unexpectedly suspended")


class ChatEndpointTests(unittest.TestCase):
    def setUp(self):
        self.data = ChatRequest(repository_id="repository-1", question="Explain authentication")
        self.app = FastAPI()
        self.app.include_router(api_router, prefix="/api/v1")

    def test_endpoint_passes_existing_app_database_and_milvus_client(self):
        db = object()
        milvus = object()
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=db, milvus_client=milvus)))
        response = ChatResponse(
            status="abstained",
            answer="The available repository context does not establish an answer.",
            repository_id="repository-1",
            commit_id=None,
            evidence_status="insufficient",
            error_reason="insufficient_evidence",
        )
        with patch("app.api.v1.endpoints.chat.answer_repository_question", new=AsyncMock(return_value=response)) as service:
            actual = run_immediate(chat(self.data, request))
        self.assertEqual(actual, response)
        service.assert_awaited_once_with(db, milvus, self.data)

    def test_endpoint_maps_repository_ownership_error_without_exposing_internals(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object(), milvus_client=None)))
        with patch(
            "app.api.v1.endpoints.chat.answer_repository_question",
            new=AsyncMock(side_effect=RetrievalServiceError(404, "Repository not found")),
        ):
            with self.assertRaises(HTTPException) as raised:
                run_immediate(chat(self.data, request))
        self.assertEqual(raised.exception.status_code, 404)
        self.assertEqual(raised.exception.detail, "Repository not found")

    def test_integrity_failure_maps_to_conflict(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object(), milvus_client=None)))
        with patch(
            "app.api.v1.endpoints.chat.answer_repository_question",
            new=AsyncMock(side_effect=ChatServiceError(409, "evidence_integrity_error")),
        ):
            with self.assertRaises(HTTPException) as raised:
                run_immediate(chat(self.data, request))
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(raised.exception.detail, "evidence integrity error")

    def test_provider_timeout_maps_to_gateway_timeout(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object(), milvus_client=None)))
        with patch(
            "app.api.v1.endpoints.chat.answer_repository_question",
            new=AsyncMock(side_effect=LLMProviderError("timeout")),
        ):
            with self.assertRaises(HTTPException) as raised:
                run_immediate(chat(self.data, request))
        self.assertEqual(raised.exception.status_code, 504)
        self.assertNotIn("credential", str(raised.exception.detail).lower())

    def test_provider_server_error_returns_clear_safe_json_detail(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object(), milvus_client=None)))
        with patch(
            "app.api.v1.endpoints.chat.answer_repository_question",
            new=AsyncMock(side_effect=LLMProviderError("server_error")),
        ):
            with self.assertRaises(HTTPException) as raised:
                run_immediate(chat(self.data, request))
        self.assertEqual(raised.exception.status_code, 502)
        self.assertEqual(
            raised.exception.detail,
            "The AI provider returned a server error. Check sanitized backend diagnostics.",
        )

    def test_unknown_citation_returns_safe_actionable_detail(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object(), milvus_client=None)))
        error = ChatServiceError(502, "response_validation_unknown_citation")
        with patch(
            "app.api.v1.endpoints.chat.answer_repository_question",
            new=AsyncMock(side_effect=error),
        ):
            with self.assertRaises(HTTPException) as raised:
                run_immediate(chat(self.data, request))
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("outside the retrieved repository evidence", raised.exception.detail)
        self.assertNotIn("unknown_citation", raised.exception.detail)

    def test_chat_route_is_registered(self):
        from app.main import app

        operation = app.openapi()["paths"]["/api/v1/chat"]
        self.assertIn("post", operation)

    def test_request_validation_rejects_out_of_range_top_k(self):
        with self.assertRaises(ValidationError):
            ChatRequest.model_validate({
                "repository_id": "repo",
                "question": "Explain authentication",
                "top_k": 0,
            })


if __name__ == "__main__":
    unittest.main()
