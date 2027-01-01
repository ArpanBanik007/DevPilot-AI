import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from app.config import Settings, settings
from app.llm.provider_factory import (
    LLMConfigurationError,
    ProviderClient,
    create_provider_client,
)
from app.llm.prompt_builder import build_prompt
from app.llm.response_generator import (
    LLMProviderError,
    LLMResponseValidationError,
    RequestScopedCallGuard,
    generate_grounded_text,
    generate_text,
)
from app.retrieval.context_builder import build_context
from app.retrieval.evidence_filter import filter_evidence

REPO = "6b2fe5d6e626ba793f43bcc6"
COMMIT = "f32fb239c6e45ad23abd3b19cc0b4f856dab6844"


def _supported_prompt():
    candidate = {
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
        "content": "def verify_user(): return True",
        "retrieval_score": 0.03,
        "retrieval_sources": ["vector", "bm25"],
        "source_ranks": {"vector": 1, "bm25": 2},
        "source_scores": {"vector": 0.8, "bm25": 4.1},
        "match_type": "hybrid",
        "matched_identifiers": [],
        "matched_fields": [],
        "is_test_file": False,
        "quality_adjustments": [],
    }
    context = build_context(filter_evidence([candidate], REPO, COMMIT), max_utf8_bytes=10000)
    return build_prompt("Where is verify_user defined?", context)


def _empty_prompt():
    context = build_context(filter_evidence([], REPO, COMMIT), max_utf8_bytes=10000)
    return build_prompt("Where is this implemented?", context)


def _integrity_prompt():
    candidate = {
        "chunk_id": "a" * 64,
        "repo_id": "wrong-repository",
        "commit_id": COMMIT,
        "file_path": "backend/app/auth.py",
        "language": "python",
        "symbol_name": "verify_user",
        "symbol_type": "function",
        "parent_symbol": None,
        "start_line": 1,
        "end_line": 1,
        "content": "pass",
    }
    context = build_context(filter_evidence([candidate], REPO, COMMIT), max_utf8_bytes=10000)
    return build_prompt("Explain this evidence", context)


async def _direct_wait_for(awaitable, timeout):
    del timeout
    return await awaitable


def run(coroutine):
    # Match this repository's immediate-coroutine test style. The generated
    # provider calls are AsyncMocks and require no real event-loop I/O.
    with patch("app.llm.response_generator.asyncio.wait_for", new=_direct_wait_for):
        try:
            return coroutine.send(None)
        except StopIteration as completed:
            return completed.value
    raise AssertionError("Coroutine unexpectedly yielded")


def generate_once(*args, **kwargs):
    """Test helper that explicitly creates one request guard per request."""
    kwargs.setdefault("request_guard", RequestScopedCallGuard())
    return generate_text(*args, **kwargs)


class LLMProviderTests(unittest.TestCase):
    def test_gemini_provider_selection_constructs_only_gemini_client(self):
        google_module = types.ModuleType("google")
        google_genai = types.ModuleType("google.genai")
        fake_client = object()
        client_constructor = unittest.mock.Mock(return_value=fake_client)
        retry_options_constructor = unittest.mock.Mock(return_value="single-attempt")
        http_options_constructor = unittest.mock.Mock(return_value="http-options")
        google_genai.Client = client_constructor
        google_genai.types = SimpleNamespace(
            HttpOptions=http_options_constructor,
            HttpRetryOptions=retry_options_constructor,
        )
        google_module.genai = google_genai
        with patch.object(settings, "GEMINI_API_KEY", "test-gemini-key"), \
             patch.object(settings, "GEMINI_MODEL", "gemini-test-model"), \
             patch.dict(sys.modules, {"google": google_module, "google.genai": google_genai}):
            selected = create_provider_client("gemini")
        self.assertEqual(selected.provider, "gemini")
        self.assertEqual(selected.model, "gemini-test-model")
        self.assertIs(selected.client, fake_client)
        client_constructor.assert_called_once()
        retry_options_constructor.assert_called_once_with(attempts=1)
        http_options_constructor.assert_called_once_with(
            timeout=int(settings.LLM_TIMEOUT_SECONDS * 1000),
            retry_options="single-attempt",
        )
        self.assertNotIn("test-gemini-key", repr(selected))

    def test_groq_provider_selection_constructs_only_groq_client(self):
        groq_module = types.ModuleType("groq")
        fake_client = object()
        client_constructor = unittest.mock.Mock(return_value=fake_client)
        groq_module.AsyncGroq = client_constructor
        with patch.object(settings, "GROQ_API_KEY", "test-groq-key"), \
             patch.object(settings, "GROQ_MODEL", "groq-test-model"), \
             patch.dict(sys.modules, {"groq": groq_module}):
            selected = create_provider_client("groq")
        self.assertEqual(selected.provider, "groq")
        self.assertEqual(selected.model, "groq-test-model")
        self.assertIs(selected.client, fake_client)
        client_constructor.assert_called_once_with(
            api_key="test-groq-key", timeout=settings.LLM_TIMEOUT_SECONDS, max_retries=0
        )

    def test_missing_gemini_key_returns_safe_configuration_error(self):
        with patch.object(settings, "GEMINI_API_KEY", "  "):
            with self.assertRaisesRegex(LLMConfigurationError, "Gemini API key is not configured"):
                create_provider_client("gemini")

    def test_missing_groq_key_returns_safe_configuration_error(self):
        with patch.object(settings, "GROQ_API_KEY", None):
            with self.assertRaisesRegex(LLMConfigurationError, "Groq API key is not configured"):
                create_provider_client("groq")

    def test_invalid_provider_and_timeout_configuration_is_rejected(self):
        base = {"MONGODB_URI": "mongodb://localhost/test"}
        with self.assertRaises(ValidationError):
            Settings(**base, LLM_PROVIDER="other")
        with self.assertRaises(ValidationError):
            Settings(**base, LLM_TIMEOUT_SECONDS=0)
        with self.assertRaises(ValidationError):
            Settings(**base, LLM_TIMEOUT_SECONDS=301)

    def test_settings_representation_redacts_provider_keys(self):
        configured = Settings(
            MONGODB_URI="mongodb://localhost/test",
            GEMINI_API_KEY="gemini-sensitive-value",
            GROQ_API_KEY="groq-sensitive-value",
        )
        rendered = repr(configured)
        self.assertNotIn("gemini-sensitive-value", rendered)
        self.assertNotIn("groq-sensitive-value", rendered)

    def test_gemini_generation_returns_normalized_metadata_and_separate_inputs(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=SimpleNamespace(text="  grounded answer  "))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        def factory(provider):
            self.assertEqual(provider, "gemini")
            return ProviderClient("gemini", "gemini-test-model", fake_client)
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            result = run(generate_once("system rules", "user prompt", client_factory=factory))
        self.assertEqual(result.answer, "grounded answer")
        self.assertEqual((result.provider, result.model, result.used_fallback),
                         ("gemini", "gemini-test-model", False))
        fake_client.aio.models.generate_content.assert_awaited_once_with(
            model="gemini-test-model", contents="user prompt",
            config={"system_instruction": "system rules"},
        )
        fake_client.aio.aclose.assert_awaited_once()
        fake_client.close.assert_called_once()

    def test_groq_generation_uses_distinct_system_and_user_messages(self):
        response = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Groq response")
        )])
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response))),
            close=AsyncMock(),
        )
        selected = []

        def factory(provider):
            selected.append(provider)
            self.assertEqual(provider, "groq")
            return ProviderClient("groq", "groq-test-model", fake_client)
        with patch.object(settings, "LLM_PROVIDER", "groq"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            result = run(generate_once("system rules", "user content", client_factory=factory))
        self.assertEqual(result.answer, "Groq response")
        self.assertEqual(result.provider, "groq")
        self.assertEqual(selected, ["groq"])
        fake_client.chat.completions.create.assert_awaited_once_with(
            model="groq-test-model",
            messages=[
                {"role": "system", "content": "system rules"},
                {"role": "user", "content": "user content"},
            ],
        )
        fake_client.close.assert_awaited_once()

    def test_timeout_is_mapped_without_provider_details(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=TimeoutError("secret-bearing detail"))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        factory = lambda provider: ProviderClient("gemini", "model", fake_client)
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "LLM_TIMEOUT_SECONDS", 1), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "question", client_factory=factory))
        self.assertEqual(raised.exception.category, "timeout")
        self.assertNotIn("secret-bearing detail", str(raised.exception))
        fake_client.aio.models.generate_content.assert_awaited_once()

    def test_rate_limit_is_mapped_safely(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=SimpleNamespace())
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        error = RuntimeError("private response details")
        error.status_code = 429
        fake_client.aio.models.generate_content.side_effect = error
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "question", client_factory=lambda _: ProviderClient("gemini", "m", fake_client)))
        self.assertEqual(raised.exception.category, "rate_limit")
        self.assertNotIn("private response details", str(raised.exception))

    def test_invalid_credentials_are_mapped_without_sdk_response_details(self):
        error = RuntimeError("credential detail must stay private")
        error.status_code = 401
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once(
                    "rules", "question",
                    client_factory=lambda _: ProviderClient("gemini", "m", fake_client),
                ))
        self.assertEqual(raised.exception.category, "invalid_credentials")
        self.assertNotIn("credential detail", str(raised.exception))

    def test_provider_server_error_is_mapped_safely(self):
        error = RuntimeError("private provider response")
        error.status_code = 503
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "question", client_factory=lambda _: ProviderClient("gemini", "m", fake_client)))
        self.assertEqual(raised.exception.category, "server_error")
        self.assertNotIn("private provider response", str(raised.exception))
        fake_client.aio.models.generate_content.assert_awaited_once()

    def test_structured_provider_diagnostic_keeps_status_and_excludes_raw_details(self):
        server_error_type = type("ServerError", (Exception,), {})
        error = server_error_type("private response and credential details")
        error.code = 503
        error.status = "UNAVAILABLE"
        error.message = "private response and credential details"
        error.details = {"message": "private response and credential details"}
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False), \
             self.assertLogs("app.llm.response_generator", level="WARNING") as captured:
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once(
                    "private prompt", "private user content",
                    client_factory=lambda _: ProviderClient("gemini", "test-model", fake_client),
                ))
        self.assertEqual(raised.exception.category, "server_error")
        line = " ".join(captured.output)
        for expected in (
            "provider=gemini", "model=test-model", "exception_class=ServerError",
            "http_status=503", "sdk_status=UNAVAILABLE", "category=server_error", "traceback=",
        ):
            self.assertIn(expected, line)
        self.assertNotIn("private response", line)
        self.assertNotIn("credential details", line)
        self.assertNotIn("private prompt", line)
        self.assertNotIn("private user content", line)

    def test_google_deadline_exceeded_504_is_classified_as_timeout(self):
        server_error_type = type("ServerError", (Exception,), {})
        error = server_error_type("private server response")
        error.code = 504
        error.status = "DEADLINE_EXCEEDED"
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False), \
             self.assertLogs("app.llm.response_generator", level="WARNING") as captured:
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once(
                    "rules", "question",
                    client_factory=lambda _: ProviderClient("gemini", "model", fake_client),
                ))
        self.assertEqual(raised.exception.category, "timeout")
        self.assertIn("http_status=504", captured.output[0])
        self.assertIn("sdk_status=DEADLINE_EXCEEDED", captured.output[0])
        self.assertIn("category=timeout", captured.output[0])

    def test_empty_or_malformed_response_is_rejected(self):
        for bad_response in (None, SimpleNamespace(text="  ")):
            fake_client = SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(
                    generate_content=AsyncMock(return_value=bad_response)
                ), aclose=AsyncMock()),
                close=unittest.mock.Mock(),
            )
            with patch.object(settings, "LLM_PROVIDER", "gemini"), \
                 patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
                with self.assertRaises(LLMProviderError) as raised:
                    run(generate_once(
                        "rules", "question",
                        client_factory=lambda _: ProviderClient("gemini", "m", fake_client),
                    ))
            self.assertEqual(raised.exception.category, "invalid_response")
            fake_client.aio.models.generate_content.assert_awaited_once()

    def test_unexpected_errors_do_not_expose_api_keys_or_prompt_content(self):
        secret = "fake-api-key-not-real"
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=RuntimeError(secret + " private prompt"))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "question", client_factory=lambda _: ProviderClient("gemini", "m", fake_client)))
        self.assertNotIn(secret, str(raised.exception))
        self.assertNotIn("private prompt", str(raised.exception))

    def test_groq_primary_selection_and_fallback_setting_are_supported(self):
        configured = Settings(
            _env_file=None,
            MONGODB_URI="mongodb://localhost/test",
            LLM_PROVIDER="groq",
            GROQ_FALLBACK_ENABLED=True,
        )
        self.assertEqual(configured.LLM_PROVIDER, "groq")
        self.assertEqual(configured.GEMINI_MODEL, "gemini-3.8-flash")
        self.assertTrue(configured.GROQ_FALLBACK_ENABLED)

    def test_disabled_fallback_does_not_construct_groq_after_gemini_failure(self):
        error = RuntimeError("temporary internal response")
        error.status_code = 503
        gemini = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        selected = []
        def factory(provider):
            selected.append(provider)
            return ProviderClient("gemini", "model", gemini)
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", False):
            with self.assertRaises(LLMProviderError):
                run(generate_once("rules", "question", client_factory=factory))
        self.assertEqual(selected, ["gemini"])

    def test_gemini_success_does_not_call_groq(self):
        gemini = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=SimpleNamespace(text="Gemini answer"))
            ), aclose=AsyncMock()), close=unittest.mock.Mock(),
        )
        groq = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock())),
            close=AsyncMock(),
        )
        selected = []

        def factory(provider):
            selected.append(provider)
            return ProviderClient(provider, f"{provider}-model", gemini if provider == "gemini" else groq)

        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            result = run(generate_once("rules", "question", client_factory=factory))
        self.assertEqual(result.answer, "Gemini answer")
        self.assertFalse(result.used_fallback)
        self.assertEqual(selected, ["gemini"])
        gemini.aio.models.generate_content.assert_awaited_once()
        groq.chat.completions.create.assert_not_awaited()

    def test_gemini_failure_calls_groq_once_with_same_content(self):
        error = RuntimeError("internal provider message")
        error.status_code = 503
        gemini = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(side_effect=error)
            ), aclose=AsyncMock()), close=unittest.mock.Mock(),
        )
        groq_result = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="fallback answer")
        )])
        groq = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=groq_result))),
            close=AsyncMock(),
        )
        selected = []

        def factory(provider):
            selected.append(provider)
            if provider == "gemini":
                return ProviderClient("gemini", "gemini-model", gemini)
            return ProviderClient("groq", "groq-model", groq)
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            result = run(generate_once("same system instruction", "same user content", client_factory=factory))
        self.assertEqual(selected, ["gemini", "groq"])
        self.assertEqual(result.answer, "fallback answer")
        self.assertEqual(result.provider, "groq")
        self.assertTrue(result.used_fallback)
        gemini.aio.models.generate_content.assert_awaited_once()
        groq.chat.completions.create.assert_awaited_once_with(
            model="groq-model",
            messages=[
                {"role": "system", "content": "same system instruction"},
                {"role": "user", "content": "same user content"},
            ],
        )

    def test_timeout_rate_limit_server_model_connection_and_empty_response_fall_back_once(self):
        failures = (
            TimeoutError("private timeout"),
            RuntimeError("private rate limit"),
            RuntimeError("private server response"),
            RuntimeError("private missing model"),
            ConnectionError("private connection detail"),
            RuntimeError("private credentials response"),
            RuntimeError("empty response is handled as invalid response"),
        )
        failures[1].status_code = 429
        failures[2].status_code = 503
        failures[3].status_code = 404
        failures[5].status_code = 401
        for index, error in enumerate(failures):
            with self.subTest(index=index):
                gemini = SimpleNamespace(
                    aio=SimpleNamespace(models=SimpleNamespace(
                        generate_content=AsyncMock(side_effect=error)
                    ), aclose=AsyncMock()), close=unittest.mock.Mock(),
                )
                if index == 6:
                    gemini.aio.models.generate_content.side_effect = None
                    gemini.aio.models.generate_content.return_value = SimpleNamespace(text=" ")
                groq = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=
                        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Groq OK"))])
                    ))), close=AsyncMock(),
                )
                selected = []

                def factory(provider):
                    selected.append(provider)
                    return ProviderClient(provider, "model", gemini if provider == "gemini" else groq)

                with patch.object(settings, "LLM_PROVIDER", "gemini"), \
                     patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
                    result = run(generate_once("rules", "question", client_factory=factory))
                self.assertEqual(result.answer, "Groq OK")
                self.assertTrue(result.used_fallback)
                self.assertEqual(selected, ["gemini", "groq"])
                gemini.aio.models.generate_content.assert_awaited_once()
                groq.chat.completions.create.assert_awaited_once()

    def test_gemini_configuration_failure_can_fall_back_to_groq_once(self):
        groq = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=
                SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="GROQ_OK"))])
            ))), close=AsyncMock(),
        )
        selected = []

        def factory(provider):
            selected.append(provider)
            if provider == "gemini":
                raise LLMConfigurationError("private configuration detail")
            return ProviderClient("groq", "model", groq)

        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            result = run(generate_once("rules", "question", client_factory=factory))
        self.assertEqual(result.answer, "GROQ_OK")
        self.assertTrue(result.used_fallback)
        self.assertEqual(selected, ["gemini", "groq"])
        groq.chat.completions.create.assert_awaited_once()

    def test_both_provider_failures_return_safe_error_without_third_attempt(self):
        gemini_error = RuntimeError("secret Gemini details")
        groq_error = RuntimeError("secret Groq details")
        selected = []
        clients = {}
        for provider, error in (("gemini", gemini_error), ("groq", groq_error)):
            client = SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(
                    generate_content=AsyncMock(side_effect=error)
                ), aclose=AsyncMock()),
                chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=error))),
                close=unittest.mock.Mock() if provider == "gemini" else AsyncMock(),
            )
            clients[provider] = client

        def factory(provider):
            selected.append(provider)
            return ProviderClient(provider, "model", clients[provider])

        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "question", client_factory=factory))
        self.assertEqual(raised.exception.category, "fallback_provider_error")
        self.assertEqual(selected, ["gemini", "groq"])
        self.assertNotIn("secret", str(raised.exception))
        clients["gemini"].aio.models.generate_content.assert_awaited_once()
        clients["groq"].chat.completions.create.assert_awaited_once()

    def test_groq_fallback_citations_are_still_validated_against_evidence(self):
        for answer, expected_valid in (
            ("Supported [[backend/app/auth.py:8-9]]", True),
            ("Invalid [[backend/app/unknown.py:1-2]]", False),
        ):
            with self.subTest(expected_valid=expected_valid):
                gemini_error = RuntimeError("private Gemini failure")
                gemini_error.status_code = 503
                gemini = SimpleNamespace(
                    aio=SimpleNamespace(models=SimpleNamespace(
                        generate_content=AsyncMock(side_effect=gemini_error)
                    ), aclose=AsyncMock()), close=unittest.mock.Mock(),
                )
                groq = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=
                        SimpleNamespace(choices=[SimpleNamespace(
                            message=SimpleNamespace(content=answer)
                        )])
                    ))), close=AsyncMock(),
                )

                def factory(provider):
                    return ProviderClient(provider, "model", gemini if provider == "gemini" else groq)

                with patch.object(settings, "LLM_PROVIDER", "gemini"), \
                     patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
                    if expected_valid:
                        result = run(generate_grounded_text(
                            _supported_prompt(), request_guard=RequestScopedCallGuard(),
                            client_factory=factory,
                        ))
                        self.assertEqual(result.citations[0].file_path, "backend/app/auth.py")
                    else:
                        with self.assertRaises(LLMResponseValidationError) as raised:
                            run(generate_grounded_text(
                                _supported_prompt(), request_guard=RequestScopedCallGuard(),
                                client_factory=factory,
                            ))
                        self.assertEqual(raised.exception.category, "unknown_citation")
                gemini.aio.models.generate_content.assert_awaited_once()
                groq.chat.completions.create.assert_awaited_once()

    def test_integrity_error_never_calls_either_provider_with_fallback_enabled(self):
        factory = unittest.mock.Mock(side_effect=AssertionError("providers must not be created"))
        with patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            with self.assertRaises(LLMResponseValidationError) as raised:
                run(generate_grounded_text(
                    _integrity_prompt(), request_guard=RequestScopedCallGuard(),
                    client_factory=factory,
                ))
        self.assertEqual(raised.exception.category, "integrity_error")
        factory.assert_not_called()

    def test_smoke_mode_can_disable_fallback_even_when_setting_is_enabled(self):
        error = RuntimeError("private Gemini failure")
        error.status_code = 503
        selected = []

        def factory(provider):
            selected.append(provider)
            client = SimpleNamespace(
                aio=SimpleNamespace(models=SimpleNamespace(
                    generate_content=AsyncMock(side_effect=error)
                ), aclose=AsyncMock()), close=unittest.mock.Mock(),
            )
            return ProviderClient(provider, "model", client)

        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            with self.assertRaises(LLMProviderError):
                run(generate_text(
                    "system", "question", request_guard=RequestScopedCallGuard(),
                    client_factory=factory, provider="gemini", allow_fallback=False,
                ))
        self.assertEqual(selected, ["gemini"])

    def test_request_guard_rejects_second_generation_attempt(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=SimpleNamespace(text="answer"))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        guard = RequestScopedCallGuard()
        factory = lambda _: ProviderClient("gemini", "model", fake_client)
        with patch.object(settings, "LLM_PROVIDER", "gemini"):
            result = run(generate_once("rules", "question", client_factory=factory,
                                      request_guard=guard))
            self.assertEqual(result.answer, "answer")
            with self.assertRaises(LLMProviderError) as raised:
                run(generate_once("rules", "again", client_factory=factory,
                                  request_guard=guard))
        self.assertEqual(raised.exception.category, "invocation_limit")
        fake_client.aio.models.generate_content.assert_awaited_once()

    def test_grounded_generation_rejects_insufficient_evidence_without_provider_call(self):
        factory = unittest.mock.Mock(side_effect=AssertionError("provider must not be created"))
        with self.assertRaises(LLMResponseValidationError) as raised:
            run(generate_grounded_text(
                _empty_prompt(), request_guard=RequestScopedCallGuard(), client_factory=factory
            ))
        self.assertEqual(raised.exception.category, "insufficient_evidence")
        factory.assert_not_called()

    def test_invalid_citation_does_not_trigger_regeneration(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=SimpleNamespace(
                    text="The answer is here [[backend/app/unknown.py:1-9]]"
                ))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"), \
             patch.object(settings, "GROQ_FALLBACK_ENABLED", True):
            with self.assertRaises(LLMResponseValidationError) as raised:
                run(generate_grounded_text(
                    _supported_prompt(),
                    request_guard=RequestScopedCallGuard(),
                    client_factory=lambda _: ProviderClient("gemini", "model", fake_client),
                ))
        self.assertEqual(raised.exception.category, "unknown_citation")
        fake_client.aio.models.generate_content.assert_awaited_once()

    def test_valid_grounded_request_invokes_provider_once_and_returns_validated_citation(self):
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(
                generate_content=AsyncMock(return_value=SimpleNamespace(
                    text="verify_user is defined here [[backend/app/auth.py:8-9]]"
                ))
            ), aclose=AsyncMock()),
            close=unittest.mock.Mock(),
        )
        with patch.object(settings, "LLM_PROVIDER", "gemini"):
            result = run(generate_grounded_text(
                _supported_prompt(),
                request_guard=RequestScopedCallGuard(),
                client_factory=lambda _: ProviderClient("gemini", "model", fake_client),
            ))
        self.assertEqual(result.answer, "verify_user is defined here [[backend/app/auth.py:8-9]]")
        self.assertEqual(result.citations[0].file_path, "backend/app/auth.py")
        fake_client.aio.models.generate_content.assert_awaited_once()

    def test_concurrent_request_guards_are_independent(self):
        barrier = threading.Barrier(2)

        def independent_request():
            guard = RequestScopedCallGuard()
            barrier.wait(timeout=2)
            guard.claim()
            return guard

        with ThreadPoolExecutor(max_workers=2) as pool:
            guards = list(pool.map(lambda _: independent_request(), range(2)))
        self.assertEqual(len(guards), 2)
        self.assertIsNot(guards[0], guards[1])


if __name__ == "__main__":
    unittest.main()
