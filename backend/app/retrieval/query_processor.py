"""Query validation that preserves code identifiers and punctuation."""

import re
from dataclasses import dataclass

from app.retrieval.errors import RetrievalServiceError

_WHITESPACE = re.compile(r"\s+")
_CODE_TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TEST_FOCUSED = re.compile(r"\b(?:tests?|testing|unit|fixtures?|assertions?|specs?)\b", re.IGNORECASE)
_EXPLICIT_IMPLEMENTATION = re.compile(
    r"\b(?:production|implementation|implemented|actual code|source code)\b", re.IGNORECASE
)
_IMPLEMENTATION_QUESTION = re.compile(
    r"^\s*(?:how|where)\b.*\b(?:work|handled|implemented|generated|connect|combine|"
    r"configured|created|checked|validated|defined|stored|searched|retrieved|used)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryFeatures:
    normalized: str
    identifiers: tuple[str, ...]
    identifier_only: bool
    test_focused: bool
    production_intent: bool


def process_query(query: str) -> str:
    if not isinstance(query, str):
        raise RetrievalServiceError(422, "Query must be text")
    normalized = _WHITESPACE.sub(" ", query).strip()
    if not normalized:
        raise RetrievalServiceError(422, "Query cannot be empty")
    if len(normalized) > 4000:
        raise RetrievalServiceError(422, "Query is too long")
    return normalized


def analyze_query(query: str) -> QueryFeatures:
    """Extract complete code-shaped identifiers and conservative query intent."""
    normalized = process_query(query)
    identifiers = tuple(dict.fromkeys(
        token for token in _CODE_TOKEN.findall(normalized)
        if "_" in token or "." in token or "$" in token or _CAMEL_BOUNDARY.search(token)
    ))
    identifier_only = bool(identifiers) and _CODE_TOKEN.fullmatch(normalized) is not None
    test_focused = bool(_TEST_FOCUSED.search(normalized))
    production_intent = not test_focused and bool(
        _EXPLICIT_IMPLEMENTATION.search(normalized)
        or _IMPLEMENTATION_QUESTION.search(normalized)
    )
    return QueryFeatures(
        normalized=normalized,
        identifiers=identifiers,
        identifier_only=identifier_only,
        test_focused=test_focused,
        production_intent=production_intent,
    )
