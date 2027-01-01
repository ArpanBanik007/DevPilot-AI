"""Repository-grounded, one-shot chat endpoint."""

import logging

from fastapi import APIRouter, HTTPException, Request
from pymilvus.exceptions import MilvusException
from pymongo.errors import PyMongoError

from app.llm.provider_factory import LLMConfigurationError
from app.llm.prompt_builder import PromptConstructionError
from app.llm.response_generator import LLMProviderError, LLMResponseValidationError
from app.diagnostics import safe_exception_traceback
from app.retrieval.errors import RetrievalServiceError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatServiceError, answer_repository_question

router = APIRouter()
logger = logging.getLogger(__name__)


def _provider_error_detail(category: str) -> str:
    details = {
        "timeout": "The configured AI provider timed out. Please try again.",
        "rate_limit": "The configured AI provider rate limit was reached. Please try again later.",
        "invalid_credentials": "The configured AI provider rejected its credentials. Check backend configuration.",
        "model_not_found": "The configured AI model is unavailable. Check the backend model setting.",
        "server_error": "The AI provider returned a server error. Check sanitized backend diagnostics.",
        "connection_error": "The backend could not connect to the configured AI provider.",
        "invalid_response": "The AI provider returned an empty or invalid response.",
        "configuration_error": "The configured AI provider is unavailable. Check backend configuration.",
        "response_validation_unknown_citation": (
            "The generated answer cited a file or line range outside the retrieved repository evidence. "
            "No answer was returned; please narrow or rephrase the question."
        ),
        "response_validation_missing_citation": (
            "The generated answer did not include a verifiable repository citation. "
            "No answer was returned; please narrow or rephrase the question."
        ),
        "response_validation_malformed_citation": (
            "The generated answer contained a malformed repository citation. "
            "No answer was returned; please narrow or rephrase the question."
        ),
    }
    if category.startswith("fallback_"):
        fallback_category = category.removeprefix("fallback_")
        fallback = details.get(fallback_category, "The AI provider fallback failed.")
        return f"The primary AI provider and fallback failed. {fallback}"
    return details.get(category, "The AI provider request failed. Check sanitized backend diagnostics.")


@router.post("/chat", response_model=ChatResponse)
async def chat(data: ChatRequest, request: Request) -> ChatResponse:
    try:
        return await answer_repository_question(
            request.app.state.db,
            getattr(request.app.state, "milvus_client", None),
            data,
        )
    except RetrievalServiceError as error:
        if error.status_code >= 500:
            logger.warning(
                "chat_retrieval_failure status=%s repository_id=%s reason=%s",
                error.status_code, data.repository_id, str(error),
            )
        detail = (
            "Repository retrieval failed while searching indexed code. Check sanitized backend diagnostics."
            if error.status_code == 502 else str(error)
        )
        raise HTTPException(status_code=error.status_code, detail=detail) from None
    except ChatServiceError as error:
        if error.status_code >= 500:
            logger.warning(
                "chat_service_failure status=%s reason=%s repository_id=%s",
                error.status_code, error.reason, data.repository_id,
            )
        raise HTTPException(
            status_code=error.status_code,
            detail=(
                _provider_error_detail(error.reason.removeprefix("provider_"))
                if error.reason.startswith("provider_")
                else _provider_error_detail(error.reason)
                if error.reason.startswith("response_validation_")
                else error.reason.replace("_", " ")
            ),
        ) from None
    except LLMResponseValidationError as error:
        status_code = 409 if error.category == "integrity_error" else 502
        raise HTTPException(
            status_code=status_code,
            detail=f"Response validation failed ({error.category})",
        ) from None
    except LLMProviderError as error:
        status_code = {
            "timeout": 504,
            "rate_limit": 429,
            "invalid_credentials": 503,
        }.get(error.category, 502)
        raise HTTPException(
            status_code=status_code,
            detail=_provider_error_detail(error.category),
        ) from None
    except LLMConfigurationError:
        raise HTTPException(status_code=503, detail="LLM provider is not configured") from None
    except PromptConstructionError as error:
        logger.warning(
            "chat_prompt_failure exception_class=%s traceback=%s",
            type(error).__name__, safe_exception_traceback(error),
        )
        raise HTTPException(status_code=502, detail="Could not construct a safe chat prompt") from None
    except PyMongoError:
        raise HTTPException(status_code=503, detail="Chat retrieval could not access MongoDB") from None
    except MilvusException as error:
        logger.warning(
            "chat_vector_failure exception_class=%s traceback=%s",
            type(error).__name__, safe_exception_traceback(error),
        )
        raise HTTPException(status_code=502, detail="Vector retrieval failed") from None
    except Exception as error:
        logger.error(
            "chat_unexpected_failure exception_class=%s traceback=%s",
            type(error).__name__, safe_exception_traceback(error),
        )
        raise HTTPException(status_code=500, detail="Chat request failed") from None
