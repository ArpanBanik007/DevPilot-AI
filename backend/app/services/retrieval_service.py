"""Repository-scoped hybrid retrieval orchestration."""

import asyncio
import logging
import re
from pathlib import PurePosixPath

from bson import ObjectId
from pymongo.errors import PyMongoError
from pymilvus import AsyncMilvusClient

from app.config import settings
from app.diagnostics import safe_exception_traceback
from app.retrieval.bm25_search import bm25_search
from app.retrieval.errors import RetrievalServiceError
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.query_processor import analyze_query
from app.retrieval.reranker import rerank
from app.retrieval.vector_search import vector_search
from app.services.repository_service import DEV_USER_ID

_IDENTIFIER_TOKEN = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)*")
_TEST_DIRECTORY_NAMES = {"test", "tests", "__tests__", "spec", "specs"}
logger = logging.getLogger(__name__)


def is_test_file(file_path: str) -> bool:
    """Recognize conventional test directories and filename patterns."""
    path = PurePosixPath(file_path.replace("\\", "/"))
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    stem = path.stem.lower()
    return (
        any(part in _TEST_DIRECTORY_NAMES for part in parts[:-1])
        or name.startswith("test_")
        or name.startswith("test.")
        or name.startswith("spec.")
        or stem.startswith("test_")
        or stem in {"test", "spec"}
        or stem.endswith("_test")
        or ".test." in name
        or ".spec." in name
    )


def _exact_identifier_matches(item: dict, identifiers: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Return complete, case-sensitive identifier matches and their fields."""
    if not identifiers:
        return [], []
    values = {
        "content": item.get("content") or "",
        "symbol_name": item.get("symbol_name") or "",
        "parent_symbol": item.get("parent_symbol") or "",
        "file_path": (item.get("file_path") or "").replace("\\", "/").replace("/", " "),
        "language": item.get("language") or "",
        "symbol_type": item.get("symbol_type") or "",
    }
    # File extensions and path separators are not part of a source identifier.
    path = PurePosixPath(str(item.get("file_path") or "").replace("\\", "/"))
    values["file_path"] = " ".join((*path.parts[:-1], path.stem))
    matched: list[str] = []
    fields: list[str] = []
    for field, value in values.items():
        complete_tokens = set(_IDENTIFIER_TOKEN.findall(str(value)))
        for identifier in identifiers:
            if identifier in complete_tokens:
                if identifier not in matched:
                    matched.append(identifier)
                if field not in fields:
                    fields.append(field)
    return matched, fields


async def retrieve_repository_chunks(
    db,
    milvus: AsyncMilvusClient | None,
    repository_id: str,
    query: str,
    top_k: int | None = None,
    commit_id: str | None = None,
) -> dict:
    query_features = analyze_query(query)
    normalized_query = query_features.normalized
    if not ObjectId.is_valid(repository_id):
        raise RetrievalServiceError(400, "Invalid repository ID")
    repository_object_id = ObjectId(repository_id)
    repository = await db.repositories.find_one({"_id": repository_object_id, "user_id": DEV_USER_ID})
    if repository is None:
        raise RetrievalServiceError(404, "Repository not found")
    if milvus is None:
        raise RetrievalServiceError(503, "Milvus is not configured or unavailable")

    job_filter = {"repository_id": repository_object_id, "status": "completed"}
    if commit_id:
        job_filter["commit_id"] = commit_id
    job = await db.indexing_jobs.find_one(
        job_filter,
        sort=[("completed_at", -1)],
        projection={"commit_id": 1, "completed_at": 1},
    )
    if job:
        selected_commit = job["commit_id"]
        generation = job.get("completed_at") or selected_commit
    elif commit_id:
        # Step 7 can index a commit when its legacy/completed job record is
        # missing. Use exact chunk keys as evidence for an explicitly scoped
        # retrieval request; never select chunks from another repo or commit.
        matching_chunk = await db.repository_chunks.find_one(
            {"repo_id": repository_id, "commit_id": commit_id},
            projection={"chunk_id": 1},
        )
        if matching_chunk is None:
            raise RetrievalServiceError(404, "No completed ingestion commit is available for retrieval")
        selected_commit = commit_id
        generation = commit_id
    else:
        raise RetrievalServiceError(404, "No completed ingestion commit is available for retrieval")
    final_top_k = top_k or settings.RETRIEVAL_TOP_K
    candidate_count = min(1000, max(final_top_k, final_top_k * settings.RETRIEVAL_CANDIDATE_MULTIPLIER))

    try:
        vector_results, bm25_results = await asyncio.gather(
            vector_search(milvus, repository_id, selected_commit, normalized_query, candidate_count),
            bm25_search(
                db, repository_id, selected_commit, generation, normalized_query, candidate_count
            ),
        )
    except RetrievalServiceError:
        raise
    except PyMongoError as error:
        logger.warning(
            "hybrid_retrieval_failure exception_class=%s category=mongodb_error traceback=%s",
            type(error).__name__, safe_exception_traceback(error),
        )
        raise RetrievalServiceError(503, "BM25 search could not read repository chunks") from error
    except Exception as error:
        logger.warning(
            "hybrid_retrieval_failure exception_class=%s category=search_error traceback=%s",
            type(error).__name__, safe_exception_traceback(error),
        )
        raise RetrievalServiceError(
            502, f"Hybrid retrieval failed ({type(error).__name__})"
        ) from error

    fused = reciprocal_rank_fusion(
        {"vector": vector_results, "bm25": bm25_results},
        top_k=candidate_count,
    )
    # Identifier-only lookups must be exact. Returning nearest neighbors for a
    # symbol that does not exist is misleading, and score cutoffs are not
    # reliable across semantic and BM25 score distributions.
    annotated = []
    for item in fused:
        matched_identifiers, matched_fields = _exact_identifier_matches(
            item, query_features.identifiers
        )
        sources = set(item.get("retrieval_sources", []))
        if matched_identifiers:
            match_type = "exact_identifier"
        elif sources == {"vector", "bm25"}:
            match_type = "hybrid"
        elif "vector" in sources:
            match_type = "semantic_neighbor"
        else:
            match_type = "keyword"
        test_file = is_test_file(item.get("file_path", ""))
        adjustments = []
        if (query_features.production_intent and test_file
                and not query_features.test_focused and not matched_identifiers):
            adjustments.append("test_file_demoted_for_production_intent")
        item.update({
            "match_type": match_type,
            "matched_identifiers": matched_identifiers,
            "matched_fields": matched_fields,
            "is_test_file": test_file,
            "quality_adjustments": adjustments,
        })
        annotated.append(item)

    if query_features.identifier_only:
        annotated = [item for item in annotated if item["match_type"] == "exact_identifier"]
    # These are explicit ordering signals; the original RRF score, source
    # ranks, and source scores are left intact for inspection and comparison.
    annotated.sort(key=lambda item: (
        item["match_type"] != "exact_identifier",
        bool(item["quality_adjustments"]),
        -item["retrieval_score"],
    ))
    if settings.RERANKER_ENABLED:
        results = await rerank(normalized_query, annotated, final_top_k)
    else:
        results = annotated[:final_top_k]
    for item in results:
        item.pop("_search_text", None)
    return {
        "success": True,
        "query": normalized_query,
        "repository_id": repository_id,
        "commit_id": selected_commit,
        "results": results,
    }
