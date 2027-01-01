"""One-shot repository chat orchestration using the existing RAG components."""

from __future__ import annotations

from app.llm.prompt_builder import PromptConstructionError, build_prompt
from app.llm.response_generator import (
    GroundedText,
    LLMProviderError,
    LLMResponseValidationError,
    RequestScopedCallGuard,
    generate_grounded_text,
)
from app.retrieval.context_builder import build_context
from app.retrieval.evidence_filter import filter_evidence
from app.retrieval.errors import RetrievalServiceError
from app.schemas.chat import ChatCitation, ChatRequest, ChatResponse, ChatSource
from app.services.retrieval_service import retrieve_repository_chunks


class ChatServiceError(RuntimeError):
    """Controlled chat failure with a safe HTTP status and reason code."""

    def __init__(self, status_code: int, reason: str):
        self.status_code = status_code
        self.reason = reason
        super().__init__(f"Chat request failed ({reason})")


def _abstention_reason(context) -> str:
    if context.skipped_for_budget_count:
        return "context_budget_exhausted"
    if context.rejection_counts.get("secret_detected"):
        return "unsafe_evidence_rejected"
    if context.rejection_counts.get("secret_scan_error"):
        return "evidence_scan_unavailable"
    if context.rejection_counts:
        return "no_safe_evidence"
    return "insufficient_evidence"


def _source(item) -> ChatSource:
    return ChatSource(
        chunk_id=item.chunk_id,
        repo_id=item.repo_id,
        commit_id=item.commit_id,
        file_path=item.file_path,
        language=item.language,
        symbol_name=item.symbol_name,
        symbol_type=item.symbol_type,
        parent_symbol=item.parent_symbol,
        start_line=item.start_line,
        end_line=item.end_line,
    )


def _citation_sources(
    generated: GroundedText,
    context,
) -> list[ChatCitation]:
    by_reference = {
        (item.file_path, item.start_line, item.end_line): item
        for item in context.selected_evidence
    }
    citations = []
    for reference in generated.citations:
        item = by_reference.get((reference.file_path, reference.start_line, reference.end_line))
        if item is None:
            raise ChatServiceError(502, "citation_metadata_missing")
        citations.append(ChatCitation(
            chunk_id=item.chunk_id,
            file_path=item.file_path,
            start_line=item.start_line,
            end_line=item.end_line,
            symbol_name=item.symbol_name,
            symbol_type=item.symbol_type,
            parent_symbol=item.parent_symbol,
        ))
    return citations


async def answer_repository_question(
    db,
    milvus,
    request: ChatRequest,
) -> ChatResponse:
    """Retrieve, filter, bound, prompt, and generate once for one request."""
    # This is the only retrieval call in this request. The retrieval service
    # performs the existing ownership and commit validation.
    retrieved = await retrieve_repository_chunks(
        db,
        milvus,
        request.repository_id,
        request.question,
        request.top_k,
        request.commit_id,
    )
    if not isinstance(retrieved, dict) or retrieved.get("success") is not True:
        raise ChatServiceError(502, "invalid_retrieval_response")

    selected_commit = retrieved.get("commit_id")
    if not isinstance(selected_commit, str) or not selected_commit:
        raise ChatServiceError(502, "missing_retrieval_commit")
    if retrieved.get("repository_id") != request.repository_id:
        raise ChatServiceError(409, "repository_scope_mismatch")
    if request.commit_id is not None and selected_commit != request.commit_id:
        raise ChatServiceError(409, "commit_scope_mismatch")
    candidates = retrieved.get("results")
    if not isinstance(candidates, list):
        raise ChatServiceError(502, "invalid_retrieval_results")

    filtered = filter_evidence(candidates, request.repository_id, selected_commit)
    context = build_context(filtered)
    if context.evidence_status == "integrity_error":
        raise ChatServiceError(409, "evidence_integrity_error")
    if context.evidence_status == "insufficient":
        return ChatResponse(
            status="abstained",
            answer="The available repository context does not establish an answer.",
            repository_id=request.repository_id,
            commit_id=selected_commit,
            evidence_status="insufficient",
            error_reason=_abstention_reason(context),
        )

    try:
        prompt = build_prompt(request.question, context)
    except PromptConstructionError:
        raise ChatServiceError(502, "prompt_construction_failed") from None

    # A fresh guard is created here for this incoming request only. It is never
    # stored globally or reused across concurrent HTTP requests.
    request_guard = RequestScopedCallGuard()
    try:
        generated = await generate_grounded_text(
            prompt,
            request_guard=request_guard,
        )
    except LLMResponseValidationError as error:
        status_code = 409 if error.category == "integrity_error" else 502
        raise ChatServiceError(status_code, f"response_validation_{error.category}") from None
    except LLMProviderError as error:
        status_code = {
            "timeout": 504,
            "rate_limit": 429,
            "invalid_credentials": 503,
        }.get(error.category, 502)
        raise ChatServiceError(status_code, f"provider_{error.category}") from None

    citations = _citation_sources(generated, context)
    return ChatResponse(
        status="answered",
        answer=generated.answer,
        repository_id=request.repository_id,
        commit_id=selected_commit,
        evidence_status=context.evidence_status,
        citations=citations,
        sources=[_source(item) for item in context.selected_evidence],
        token_count=None,
    )
