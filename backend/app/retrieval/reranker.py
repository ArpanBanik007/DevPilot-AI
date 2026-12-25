"""Optional reranker interface; disabled mode preserves RRF order."""

from app.config import settings
from app.retrieval.errors import RetrievalServiceError


async def rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    del query
    # A cross encoder can be added here later. No LLM or large model is loaded
    # until a concrete reranker is selected and enabled.
    if not settings.RERANKER_ENABLED:
        return candidates[:top_k]
    raise RetrievalServiceError(501, "Reranking is enabled but no reranker is configured")
