"""Query validation that preserves code identifiers and punctuation."""

import re

from app.retrieval.errors import RetrievalServiceError

_WHITESPACE = re.compile(r"\s+")


def process_query(query: str) -> str:
    if not isinstance(query, str):
        raise RetrievalServiceError(422, "Query must be text")
    normalized = _WHITESPACE.sub(" ", query).strip()
    if not normalized:
        raise RetrievalServiceError(422, "Query cannot be empty")
    if len(normalized) > 4000:
        raise RetrievalServiceError(422, "Query is too long")
    return normalized
