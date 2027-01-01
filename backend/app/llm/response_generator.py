"""Provider-neutral, timeout-bounded text generation with safe errors."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Callable

from app.config import settings
from app.diagnostics import safe_exception_traceback
from app.llm.prompt_builder import (
    CitationReference,
    PromptBundle,
    validate_answer_citations,
)
from app.llm.provider_factory import (
    LLMConfigurationError,
    ProviderClient,
    ProviderName,
    create_provider_client,
)

logger = logging.getLogger(__name__)

_SAFE_PROVIDER_STATUSES = {
    "CANCELLED", "DEADLINE_EXCEEDED", "FAILED_PRECONDITION", "INTERNAL",
    "INVALID_ARGUMENT", "NOT_FOUND", "PERMISSION_DENIED", "RESOURCE_EXHAUSTED",
    "UNAUTHENTICATED", "UNAVAILABLE", "UNKNOWN",
}


@dataclass(frozen=True)
class GeneratedText:
    answer: str
    provider: ProviderName
    model: str
    used_fallback: bool = False


class LLMProviderError(RuntimeError):
    """Safe provider failure category; never includes SDK response details."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(f"LLM provider request failed ({category})")


class LLMResponseValidationError(RuntimeError):
    """Safe deterministic response-validation failure."""

    def __init__(self, category: str):
        self.category = category
        super().__init__(f"LLM response validation failed ({category})")


class RequestScopedCallGuard:
    """Allow one generation operation for one inbound request scope.

    Create one instance per incoming user request and pass it to every
    generation operation belonging to that request. A single operation may
    make one primary attempt and one configured fallback attempt. This state
    is never shared globally, so independent concurrent requests do not block
    each other.
    """

    def __init__(self) -> None:
        self._invoked = False

    def claim(self) -> None:
        if self._invoked:
            raise LLMProviderError("invocation_limit")
        self._invoked = True


@dataclass(frozen=True)
class GroundedText:
    answer: str
    provider: ProviderName
    model: str
    citations: tuple[CitationReference, ...]


def _status_code(error: Exception) -> int | None:
    response = getattr(error, "response", None)
    status = (
        getattr(error, "status_code", None)
        or getattr(error, "code", None)
        or getattr(response, "status_code", None)
    )
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _failure_category(error: Exception) -> str:
    if isinstance(error, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    mro_names = {base.__name__ for base in type(error).__mro__}
    if mro_names.intersection({"TimeoutException", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout"}):
        return "timeout"
    sdk_status = getattr(error, "status", None)
    if not isinstance(sdk_status, str):
        sdk_status = getattr(sdk_status, "name", None)
    if sdk_status == "DEADLINE_EXCEEDED":
        return "timeout"
    status = _status_code(error)
    if status in (408, 504):
        return "timeout"
    if status == 429:
        return "rate_limit"
    if status in (401, 403):
        return "invalid_credentials"
    if status == 404:
        return "model_not_found"
    if status is not None and status >= 500:
        return "server_error"
    if type(error).__name__ in {"APITimeoutError", "TimeoutException"}:
        return "timeout"
    if type(error).__name__ in {"RateLimitError"}:
        return "rate_limit"
    if type(error).__name__ in {"AuthenticationError", "PermissionDeniedError"}:
        return "invalid_credentials"
    if type(error).__name__ in {"InternalServerError", "ServerError"}:
        return "server_error"
    if mro_names.intersection({"ConnectError", "NetworkError", "RemoteProtocolError", "TransportError"}):
        return "connection_error"
    if isinstance(error, (ConnectionError, OSError)):
        return "connection_error"
    return "provider_error"


def _safe_provider_status(error: Exception) -> str:
    status = getattr(error, "status", None)
    if not isinstance(status, str):
        status = getattr(status, "name", None)
    if not isinstance(status, str):
        return "NONE"
    normalized = status.upper()
    return normalized if normalized in _SAFE_PROVIDER_STATUSES else "OTHER"


def _safe_exception_class(error: Exception) -> str:
    name = type(error).__name__
    return name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", name) else "UnknownError"


def _safe_model_name(model: str) -> str:
    return model if re.fullmatch(r"[A-Za-z0-9._/-]{1,128}", model) else "unrecognized"


def _log_provider_failure(
    provider: ProviderName,
    model: str,
    error: Exception,
    category: str,
) -> None:
    """Log only allowlisted, content-free provider failure metadata."""
    status_code = _status_code(error)
    safe_code = status_code if status_code is not None and 100 <= status_code <= 599 else "none"
    logger.warning(
        "llm_provider_failure provider=%s model=%s exception_class=%s "
        "http_status=%s sdk_status=%s category=%s traceback=%s",
        provider,
        _safe_model_name(model),
        _safe_exception_class(error),
        safe_code,
        _safe_provider_status(error),
        category,
        safe_exception_traceback(error),
    )


def _extract_gemini_text(response) -> str:
    text = getattr(response, "text", None)
    return text.strip() if isinstance(text, str) else ""


def _extract_groq_text(response) -> str:
    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    return content.strip() if isinstance(content, str) else ""


async def _close_client(provider_client: ProviderClient) -> None:
    client = provider_client.client
    try:
        if provider_client.provider == "gemini":
            async_client = getattr(client, "aio", None)
            if async_client is not None:
                await async_client.aclose()
            close = getattr(client, "close", None)
            if close is not None:
                close()
        else:
            close = getattr(client, "close", None)
            if close is not None:
                await close()
    except Exception:
        # Cleanup failures must not replace a safe generation result/error.
        return


async def _generate_with_client(
    provider_client: ProviderClient,
    system_instruction: str,
    user_content: str,
) -> str:
    if provider_client.provider == "gemini":
        response = await provider_client.client.aio.models.generate_content(
            model=provider_client.model,
            contents=user_content,
            config={"system_instruction": system_instruction},
        )
        answer = _extract_gemini_text(response)
    else:
        response = await provider_client.client.chat.completions.create(
            model=provider_client.model,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
        )
        answer = _extract_groq_text(response)
    if not answer:
        raise LLMProviderError("invalid_response")
    return answer


async def _run_provider(
    provider: ProviderName,
    system_instruction: str,
    user_content: str,
    client_factory: Callable[[ProviderName], ProviderClient],
) -> GeneratedText:
    try:
        provider_client = client_factory(provider)
    except LLMConfigurationError as error:
        model = settings.GEMINI_MODEL if provider == "gemini" else settings.GROQ_MODEL
        _log_provider_failure(provider, model, error, "configuration_error")
        raise
    except Exception as error:
        category = _failure_category(error)
        model = settings.GEMINI_MODEL if provider == "gemini" else settings.GROQ_MODEL
        _log_provider_failure(provider, model, error, category)
        raise LLMProviderError(category) from None
    try:
        answer = await asyncio.wait_for(
            _generate_with_client(provider_client, system_instruction, user_content),
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
        return GeneratedText(answer, provider_client.provider, provider_client.model)
    except LLMProviderError as error:
        _log_provider_failure(
            provider_client.provider, provider_client.model, error, error.category
        )
        raise
    except Exception as error:
        category = _failure_category(error)
        _log_provider_failure(provider_client.provider, provider_client.model, error, category)
        raise LLMProviderError(category) from None
    finally:
        await _close_client(provider_client)


async def generate_text(
    system_instruction: str,
    user_content: str,
    *,
    request_guard: RequestScopedCallGuard,
    client_factory: Callable[[ProviderName], ProviderClient] | None = None,
    provider: ProviderName | None = None,
    allow_fallback: bool = True,
) -> GeneratedText:
    """Run one primary attempt and, when configured, at most one Groq fallback.

    A caller handling one inbound request should create and reuse one
    ``RequestScopedCallGuard``. The guard allows one generation operation;
    this operation may make two sequential provider attempts at most.
    """
    factory = client_factory or create_provider_client
    primary: ProviderName = provider or settings.LLM_PROVIDER
    request_guard.claim()
    try:
        return await _run_provider(primary, system_instruction, user_content, factory)
    except (LLMProviderError, LLMConfigurationError):
        if not (
            allow_fallback
            and primary == "gemini"
            and settings.GROQ_FALLBACK_ENABLED
        ):
            raise

    # The fallback is a single direct Groq attempt. Its failure is returned as
    # one safe category; no second fallback or regeneration is possible.
    try:
        fallback = await _run_provider("groq", system_instruction, user_content, factory)
    except (LLMProviderError, LLMConfigurationError) as error:
        category = error.category if isinstance(error, LLMProviderError) else "configuration_error"
        raise LLMProviderError(f"fallback_{category}") from None
    return GeneratedText(
        answer=fallback.answer,
        provider=fallback.provider,
        model=fallback.model,
        used_fallback=True,
    )


async def generate_grounded_text(
    prompt: PromptBundle,
    *,
    request_guard: RequestScopedCallGuard,
    client_factory: Callable[[ProviderName], ProviderClient] | None = None,
) -> GroundedText:
    """Generate once from supported evidence and validate citations locally.

    Insufficient or scope-invalid evidence is rejected before any provider
    client is created. Citation failures return a safe error; no repair or
    second generation is attempted.
    """
    if prompt.evidence_status == "integrity_error":
        raise LLMResponseValidationError("integrity_error")
    if prompt.evidence_status == "insufficient":
        raise LLMResponseValidationError("insufficient_evidence")

    generated = await generate_text(
        prompt.system_instruction,
        prompt.user_content,
        client_factory=client_factory,
        request_guard=request_guard,
    )
    validation = validate_answer_citations(generated.answer, prompt.allowed_citations)
    if not validation.valid:
        raise LLMResponseValidationError(validation.reason or "invalid_citation")
    return GroundedText(
        answer=generated.answer,
        provider=generated.provider,
        model=generated.model,
        citations=validation.citations,
    )

