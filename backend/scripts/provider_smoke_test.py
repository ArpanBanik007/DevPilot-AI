"""Make one credential-safe, database-free provider connectivity check.

Run from ``backend`` with ``python -m scripts.provider_smoke_test gemini``,
``python -m scripts.provider_smoke_test groq``, or ``... fallback``. The first
two are isolated one-provider checks; the fallback mode runs Gemini once and
then Groq at most once. It never prints returned text or credentials.
"""

from __future__ import annotations

import argparse
import asyncio

from app.llm.provider_factory import LLMConfigurationError
from app.llm.response_generator import (
    LLMProviderError,
    RequestScopedCallGuard,
    generate_text,
)
from app.llm.provider_factory import ProviderName


async def _check(mode: str) -> int:
    fallback_mode = mode == "fallback"
    provider: ProviderName = "gemini" if fallback_mode else mode
    expected = "FALLBACK_OK" if fallback_mode else (
        "GEMINI_OK" if provider == "gemini" else "GROQ_OK"
    )
    try:
        result = await generate_text(
            "Return only the exact requested text.",
            f"Reply with exactly: {expected}",
            request_guard=RequestScopedCallGuard(),
            provider=provider,
            allow_fallback=fallback_mode,
        )
    except LLMConfigurationError:
        print(f"mode={mode} status=failed category=configuration_error")
        return 1
    except LLMProviderError as error:
        print(f"mode={mode} status=failed category={error.category}")
        return 1
    except Exception:
        print(f"mode={mode} status=failed category=unexpected_error")
        return 1

    if result.answer.strip() == expected and (fallback_mode or result.provider == provider):
        print(
            f"mode={mode} status=ok provider={result.provider} "
            f"fallback_used={str(result.used_fallback).lower()} model={result.model}"
        )
        return 0
    print(f"mode={mode} status=failed category=response_mismatch")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gemini", "groq", "fallback"))
    args = parser.parse_args()
    return asyncio.run(_check(args.mode))


if __name__ == "__main__":
    raise SystemExit(main())
