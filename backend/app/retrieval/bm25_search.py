"""Commit-scoped BM25 search with a bounded, generation-aware in-memory cache."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from threading import RLock

from app.config import settings

_CODE_TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*|\d+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _code_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _CODE_TOKEN.findall(text):
        tokens.append(raw.casefold())
        for part in _CAMEL_BOUNDARY.sub(" ", raw).replace("_", " ").replace(".", " ").split():
            normalized = part.casefold()
            if normalized and normalized not in tokens[-1:]:
                tokens.append(normalized)
    return tokens


@dataclass
class _CachedIndex:
    repo_id: str
    commit_id: str
    generation: str
    retriever: object
    tokenizer: object
    documents: list[dict]
    lock: RLock


_CACHE: OrderedDict[tuple[str, str, str], _CachedIndex] = OrderedDict()
_CACHE_LOCK = asyncio.Lock()
_CACHE_STATE_LOCK = RLock()


def invalidate_repository_cache(repo_id: str, commit_id: str | None = None) -> None:
    """Drop cached corpus entries when indexing detects changed chunk content."""
    with _CACHE_STATE_LOCK:
        for key in list(_CACHE):
            if key[0] == repo_id and (commit_id is None or key[1] == commit_id):
                _CACHE.pop(key, None)


async def _build_index(db, repo_id: str, commit_id: str, generation: str) -> _CachedIndex:
    cursor = db.repository_chunks.find(
        {"repo_id": repo_id, "commit_id": commit_id},
        {
            "_id": 0, "chunk_id": 1, "repo_id": 1, "commit_id": 1,
            "file_path": 1, "language": 1, "symbol_name": 1,
            "symbol_type": 1, "parent_symbol": 1, "start_line": 1,
            "end_line": 1, "content": 1,
        },
    ).sort("chunk_id", 1)
    documents = []
    async for doc in cursor:
        if not isinstance(doc.get("content"), str) or not doc["content"].strip():
            continue
        search_text = " ".join(str(doc.get(field) or "") for field in (
            "content", "symbol_name", "file_path", "language", "symbol_type", "parent_symbol"
        ))
        documents.append({**doc, "_search_text": search_text})
    if not documents:
        return _CachedIndex(repo_id, commit_id, generation, None, None, [], RLock())

    try:
        import bm25s
        from bm25s.tokenization import Tokenizer

        tokenizer = Tokenizer(splitter=_code_tokens, stopwords=[])
        corpus_tokens = tokenizer.tokenize(
            [doc["_search_text"] for doc in documents], show_progress=False
        )
        retriever = bm25s.BM25(method="lucene", corpus=documents)
        retriever.index(corpus_tokens, show_progress=False)
    except Exception as error:
        raise RuntimeError(f"Could not build BM25 index ({type(error).__name__})") from error
    return _CachedIndex(repo_id, commit_id, generation, retriever, tokenizer, documents, RLock())


async def _get_index(db, repo_id: str, commit_id: str, generation: str) -> _CachedIndex:
    key = (repo_id, commit_id, generation)
    async with _CACHE_LOCK:
        with _CACHE_STATE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                _CACHE.move_to_end(key)
                return cached
        # A changed completed-ingestion generation invalidates stale data for
        # this commit. Older commits remain valid for explicitly scoped searches.
        invalidate_repository_cache(repo_id, commit_id)
        cached = await _build_index(db, repo_id, commit_id, generation)
        with _CACHE_STATE_LOCK:
            _CACHE[key] = cached
            while (
                len({entry.repo_id for entry in _CACHE.values()}) > settings.BM25_CACHE_MAX_REPOSITORIES
                or len(_CACHE) > settings.BM25_CACHE_MAX_REPOSITORIES * 4
            ):
                _CACHE.popitem(last=False)
        return cached


def _search_index(index: _CachedIndex, query: str, top_k: int) -> list[dict]:
    if not index.documents or index.retriever is None:
        return []
    query_tokens = index.tokenizer.tokenize([query], show_progress=False)
    with index.lock:
        response = index.retriever.retrieve(
            query_tokens, k=min(top_k, len(index.documents)), show_progress=False
        )
    results = response.documents if hasattr(response, "documents") else response[0]
    scores = response.scores if hasattr(response, "scores") else response[1]
    ranked = []
    for doc, score in zip(results[0], scores[0]):
        numeric_score = float(score)
        if numeric_score <= 0:
            continue
        ranked.append({**doc, "score": numeric_score, "_search_text": None})
    return ranked


async def bm25_search(
    db,
    repo_id: str,
    commit_id: str,
    generation: datetime | str,
    query: str,
    top_k: int,
) -> list[dict]:
    generation_key = generation.isoformat() if isinstance(generation, datetime) else str(generation)
    index = await _get_index(db, repo_id, commit_id, generation_key)
    return await asyncio.to_thread(_search_index, index, query, top_k)
