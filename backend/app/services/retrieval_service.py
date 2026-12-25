"""Repository-scoped hybrid retrieval orchestration."""

import asyncio

from bson import ObjectId
from pymongo.errors import PyMongoError
from pymilvus import AsyncMilvusClient

from app.config import settings
from app.retrieval.bm25_search import bm25_search
from app.retrieval.errors import RetrievalServiceError
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.query_processor import process_query
from app.retrieval.reranker import rerank
from app.retrieval.vector_search import vector_search
from app.services.repository_service import DEV_USER_ID


async def retrieve_repository_chunks(
    db,
    milvus: AsyncMilvusClient | None,
    repository_id: str,
    query: str,
    top_k: int | None = None,
    commit_id: str | None = None,
) -> dict:
    normalized_query = process_query(query)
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
    if not job:
        raise RetrievalServiceError(404, "No completed ingestion commit is available for retrieval")
    selected_commit = job["commit_id"]
    generation = job.get("completed_at") or selected_commit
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
        raise RetrievalServiceError(503, "BM25 search could not read repository chunks") from error
    except Exception as error:
        raise RetrievalServiceError(
            502, f"Hybrid retrieval failed ({type(error).__name__})"
        ) from error

    fused = reciprocal_rank_fusion(
        {"vector": vector_results, "bm25": bm25_results},
        top_k=candidate_count,
    )
    if settings.RERANKER_ENABLED:
        results = await rerank(normalized_query, fused, final_top_k)
    else:
        results = fused[:final_top_k]
    for item in results:
        item.pop("_search_text", None)
    return {
        "success": True,
        "query": normalized_query,
        "repository_id": repository_id,
        "commit_id": selected_commit,
        "results": results,
    }
