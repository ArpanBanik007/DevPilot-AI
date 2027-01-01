"""Explicit, credential-safe construction of configured LLM clients."""

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import SecretStr

from app.config import settings

ProviderName = Literal["gemini", "groq"]


class LLMConfigurationError(RuntimeError):
    """The selected provider cannot be created from current configuration."""


@dataclass(frozen=True)
class ProviderClient:
    provider: ProviderName
    model: str
    client: Any


def _secret_value(value: SecretStr | str | None) -> str:
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return (value or "").strip()


def create_provider_client(provider: ProviderName | None = None) -> ProviderClient:
    """Build one provider client, importing its SDK only when selected."""
    selected = provider or settings.LLM_PROVIDER
    if selected == "gemini":
        api_key = _secret_value(settings.GEMINI_API_KEY)
        if not api_key:
            raise LLMConfigurationError("Gemini API key is not configured")
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise LLMConfigurationError("Gemini provider SDK is unavailable") from error
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.LLM_TIMEOUT_SECONDS * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return ProviderClient("gemini", settings.GEMINI_MODEL, client)

    if selected == "groq":
        api_key = _secret_value(settings.GROQ_API_KEY)
        if not api_key:
            raise LLMConfigurationError("Groq API key is not configured")
        try:
            from groq import AsyncGroq
        except ImportError as error:
            raise LLMConfigurationError("Groq provider SDK is unavailable") from error
        client = AsyncGroq(
            api_key=api_key,
            timeout=settings.LLM_TIMEOUT_SECONDS,
            max_retries=0,
        )
        return ProviderClient("groq", settings.GROQ_MODEL, client)

    # Pydantic validates settings at startup; keep this guard for explicit calls.
    raise LLMConfigurationError("LLM provider must be 'gemini' or 'groq'")

