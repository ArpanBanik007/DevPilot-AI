import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, patch

from app.llm.prompt_builder import CitationReference
from app.llm.response_generator import (
    GroundedText,
    LLMProviderError,
    LLMResponseValidationError,
    RequestScopedCallGuard,
)
from app.retrieval.errors import RetrievalServiceError
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatServiceError, answer_repository_question

REPO = "6b2fe5d6e626ba793f43bcc6"
COMMIT = "f32fb239c6e45ad23abd3b19cc0b4f856dab6844"


def candidate(content="def verify_user():\n    return True", **updates):
    item = {
        "chunk_id": "a" * 64,
        "repo_id": REPO,
        "commit_id": COMMIT,
        "file_path": "backend/app/auth.py",
        "language": "python",
        "symbol_name": "verify_user",
        "symbol_type": "function",
        "parent_symbol": None,
        "start_line": 8,
        "end_line": 9,
        "content": content,
        "retrieval_score": 0.03,
        "retrieval_sources": ["vector", "bm25"],
        "source_ranks": {"vector": 1, "bm25": 2},
    }
    item.update(updates)
    return item


def retrieval_result(*items, **updates):
    value = {
        "success": True,
        "query": "How is the user verified?",
        "repository_id": REPO,
        "commit_id": COMMIT,
        "results": list(items),
    }
    value.update(updates)
    return value


def run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked chat coroutine unexpectedly suspended")


class ChatServiceTests(unittest.TestCase):
    def setUp(self):
        self.request = ChatRequest(
            repository_id=REPO,
            question="How is the user verified?",
            commit_id=COMMIT,
            top_k=5,
        )
        self.grounded = GroundedText(
            "verify_user checks the supplied value. [[backend/app/auth.py:8-9]]",
            "gemini",
            "test-model",
            (CitationReference("backend/app/auth.py", 8, 9),),
        )

    def test_success_calls_each_stage_once_in_order_and_returns_exact_metadata(self):
        events = []
        original_filter = __import__(
            "app.services.chat_service", fromlist=["filter_evidence"]
        ).filter_evidence
        original_context = __import__(
            "app.services.chat_service", fromlist=["build_context"]
        ).build_context
        original_prompt = __import__(
            "app.services.chat_service", fromlist=["build_prompt"]
        ).build_prompt

        async def retrieve(*args):
            events.append("retrieve")
            return retrieval_result(candidate())

        def filter_call(*args):
            events.append("filter")
            return original_filter(*args)

        def context_call(*args):
            events.append("context")
            return original_context(*args)

        def prompt_call(*args):
            events.append("prompt")
            return original_prompt(*args)

        async def generate(prompt, *, request_guard):
            events.append("generate")
            self.assertIsInstance(request_guard, RequestScopedCallGuard)
            return self.grounded

        with (
            patch("app.services.chat_service.retrieve_repository_chunks", side_effect=retrieve) as retrieval,
            patch("app.services.chat_service.filter_evidence", side_effect=filter_call),
            patch("app.services.chat_service.build_context", side_effect=context_call),
            patch("app.services.chat_service.build_prompt", side_effect=prompt_call),
            patch("app.services.chat_service.generate_grounded_text", side_effect=generate) as provider,
        ):
            result = run_immediate(answer_repository_question(object(), object(), self.request))

        self.assertEqual(events, ["retrieve", "filter", "context", "prompt", "generate"])
        retrieval.assert_called_once()
        provider.assert_called_once()
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.evidence_status, "supported")
        self.assertEqual(result.commit_id, COMMIT)
        self.assertIsNone(result.token_count)
        self.assertEqual(result.citations[0].file_path, "backend/app/auth.py")
        self.assertEqual((result.citations[0].start_line, result.citations[0].end_line), (8, 9))
        self.assertEqual(result.sources[0].symbol_name, "verify_user")

    def test_empty_evidence_abstains_without_provider_call(self):
        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result())) as retrieval,
            patch("app.services.chat_service.generate_grounded_text", new=AsyncMock()) as provider,
        ):
            result = run_immediate(answer_repository_question(object(), object(), self.request))
        retrieval.assert_awaited_once()
        provider.assert_not_awaited()
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.error_reason, "insufficient_evidence")
        self.assertIsNone(result.token_count)

    def test_secret_rejected_evidence_never_reaches_provider(self):
        secret_like = "GITHUB_TOKEN=" + "x" * 40
        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate(secret_like)))) as retrieval,
            patch("app.services.chat_service.generate_grounded_text", new=AsyncMock()) as provider,
        ):
            result = run_immediate(answer_repository_question(object(), object(), self.request))
        retrieval.assert_awaited_once()
        provider.assert_not_awaited()
        self.assertEqual(result.status, "abstained")
        self.assertEqual(result.error_reason, "unsafe_evidence_rejected")
        self.assertNotIn("x" * 40, result.answer)

    def test_scope_mismatch_is_integrity_error_and_never_generates(self):
        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate(repo_id="other")))) as retrieval,
            patch("app.services.chat_service.generate_grounded_text", new=AsyncMock()) as provider,
        ):
            with self.assertRaises(ChatServiceError) as raised:
                run_immediate(answer_repository_question(object(), object(), self.request))
        self.assertEqual(raised.exception.reason, "evidence_integrity_error")
        retrieval.assert_awaited_once()
        provider.assert_not_awaited()

    def test_retrieval_ownership_or_commit_error_propagates_without_provider_call(self):
        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(side_effect=RetrievalServiceError(404, "Repository not found"))) as retrieval,
            patch("app.services.chat_service.generate_grounded_text", new=AsyncMock()) as provider,
        ):
            with self.assertRaises(RetrievalServiceError):
                run_immediate(answer_repository_question(object(), object(), self.request))
        retrieval.assert_awaited_once()
        provider.assert_not_awaited()

    def test_provider_timeout_or_failure_is_not_retried(self):
        for error in (LLMProviderError("timeout"), LLMProviderError("provider_error")):
            with self.subTest(category=error.category):
                with (
                    patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate()))),
                    patch("app.services.chat_service.generate_grounded_text", new=AsyncMock(side_effect=error)) as provider,
                ):
                    with self.assertRaises(ChatServiceError):
                        run_immediate(answer_repository_question(object(), object(), self.request))
                provider.assert_awaited_once()

    def test_timeout_uses_gateway_timeout_and_empty_provider_text_is_not_retried(self):
        for error, expected_status in (
            (LLMProviderError("timeout"), 504),
            (LLMProviderError("invalid_response"), 502),
        ):
            with self.subTest(category=error.category):
                with (
                    patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate()))),
                    patch("app.services.chat_service.generate_grounded_text", new=AsyncMock(side_effect=error)) as provider,
                ):
                    with self.assertRaises(ChatServiceError) as raised:
                        run_immediate(answer_repository_question(object(), object(), self.request))
                self.assertEqual(raised.exception.status_code, expected_status)
                provider.assert_awaited_once()

    def test_invalid_citation_is_not_repaired_or_regenerated(self):
        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate()))),
            patch("app.services.chat_service.generate_grounded_text", new=AsyncMock(side_effect=LLMResponseValidationError("unknown_citation"))) as provider,
        ):
            with self.assertRaises(ChatServiceError) as raised:
                run_immediate(answer_repository_question(object(), object(), self.request))
        self.assertEqual(raised.exception.reason, "response_validation_unknown_citation")
        provider.assert_awaited_once()

    def test_each_request_gets_a_distinct_guard(self):
        guards = []

        async def generate(prompt, *, request_guard):
            guards.append(request_guard)
            return self.grounded

        with (
            patch("app.services.chat_service.retrieve_repository_chunks", new=AsyncMock(return_value=retrieval_result(candidate()))),
            patch("app.services.chat_service.generate_grounded_text", side_effect=generate) as provider,
        ):
            run_immediate(answer_repository_question(object(), object(), self.request))
            run_immediate(answer_repository_question(object(), object(), self.request))
        self.assertEqual(provider.await_count, 2)
        self.assertEqual(len({id(guard) for guard in guards}), 2)

    def test_concurrent_requests_use_independent_guards_and_single_calls(self):
        barrier = threading.Barrier(2)
        guards = []
        guard_lock = threading.Lock()

        async def retrieve(*args):
            barrier.wait(timeout=5)
            return retrieval_result(candidate())

        async def generate(prompt, *, request_guard):
            with guard_lock:
                guards.append(request_guard)
            return self.grounded

        def invoke():
            return run_immediate(answer_repository_question(object(), object(), self.request))

        with (
            patch("app.services.chat_service.retrieve_repository_chunks", side_effect=retrieve) as retrieval,
            patch("app.services.chat_service.generate_grounded_text", side_effect=generate) as provider,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            results = [future.result(timeout=10) for future in (pool.submit(invoke), pool.submit(invoke))]
        self.assertEqual([item.status for item in results], ["answered", "answered"])
        self.assertEqual(retrieval.await_count, 2)
        self.assertEqual(provider.await_count, 2)
        self.assertEqual(len({id(guard) for guard in guards}), 2)


if __name__ == "__main__":
    unittest.main()
