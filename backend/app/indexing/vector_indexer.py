"""Lease-safe, incremental MongoDB chunk indexing into Milvus/Zilliz."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from datetime import datetime, timedelta, timezone

from bson import ObjectId
from pymongo import ReturnDocument, UpdateOne
from pymongo.errors import PyMongoError
from pymilvus import AsyncMilvusClient

from app.config import settings
from app.db.milvus import COLLECTION_NAME, MilvusConfigurationError, VECTOR_FIELD, VECTOR_SIZE
from app.embeddings.embedding_service import embedding_service
from app.services.repository_service import DEV_USER_ID

logger = logging.getLogger(__name__)


class IndexingError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"developerpilot:chunk:{chunk_id}"))


def _candidate_query(repo_id: str, commit_id: str) -> dict:
    now = datetime.now(timezone.utc)
    return {
        "repo_id": repo_id,
        "commit_id": commit_id,
        "$or": [
            {"indexing_status": {"$exists": False}},
            {"indexing_status": "pending"},
            {"indexing_status": "failed", "retry_count": {"$lt": settings.INDEXING_MAX_RETRIES}},
            {
                "indexing_status": "indexing",
                "indexing_lease_expires_at": {"$lte": now},
            },
            {"indexing_status": "indexed"},
        ],
    }


async def _claim_chunk(collection, candidate: dict, lease_id: str, now: datetime) -> dict | None:
    content = candidate.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    digest = _content_hash(content)
    status = candidate.get("indexing_status")
    model_version = embedding_service.model_version
    if (
        status == "indexed"
        and candidate.get("indexed_content_hash") == digest
        and candidate.get("embedding_model_version") == model_version
        and candidate.get("vector_store") == "milvus"
    ):
        return None

    claimable = [
        {"indexing_status": {"$exists": False}},
        {"indexing_status": "pending"},
        {"indexing_status": "failed", "retry_count": {"$lt": settings.INDEXING_MAX_RETRIES}},
        {
            "indexing_status": "indexing",
            "indexing_lease_expires_at": {"$lte": now},
        },
        {
            "indexing_status": "indexed",
            "$or": [
                {"indexed_content_hash": {"$ne": digest}},
                {"embedding_model_version": {"$ne": model_version}},
                {"vector_store": {"$ne": "milvus"}},
            ],
        },
    ]
    result = await collection.find_one_and_update(
        {"_id": candidate["_id"], "content": content, "$or": claimable},
        {
            "$set": {
                "indexing_status": "indexing",
                "content_hash": digest,
                "indexing_lease_id": lease_id,
                "indexing_lease_expires_at": now + timedelta(seconds=settings.INDEXING_LEASE_SECONDS),
            },
            "$unset": {"last_error": ""},
            "$inc": {"retry_count": 1},
        },
        return_document=ReturnDocument.AFTER,
    )
    return result


async def _mark_indexed(collection, claimed: list[dict], point_ids: dict[str, str], lease_id: str) -> int:
    operations = []
    now = datetime.now(timezone.utc)
    for chunk in claimed:
        chunk_id = chunk["chunk_id"]
        digest = chunk["content_hash"]
        operations.append(UpdateOne(
            {"_id": chunk["_id"], "indexing_lease_id": lease_id, "indexing_status": "indexing"},
            {"$set": {
                "indexing_status": "indexed",
                "indexed_content_hash": digest,
                "content_hash": digest,
                "embedding_model_version": embedding_service.model_version,
                "vector_store": "milvus",
                "indexed_at": now,
                "milvus_point_id": point_ids[chunk_id],
            }, "$unset": {"indexing_lease_id": "", "indexing_lease_expires_at": "", "last_error": ""}},
        ))
    if not operations:
        return 0
    result = await collection.bulk_write(operations, ordered=False)
    return result.modified_count


async def _mark_failed(collection, claimed: list[dict], lease_id: str, error_type: str) -> None:
    if not claimed:
        return
    await collection.bulk_write([
        UpdateOne(
            {"_id": chunk["_id"], "indexing_lease_id": lease_id, "indexing_status": "indexing"},
            {"$set": {"indexing_status": "failed", "last_error": error_type},
             "$unset": {"indexing_lease_id": "", "indexing_lease_expires_at": ""}},
        )
        for chunk in claimed
    ], ordered=False)


async def _latest_completed_commit(db, repository_object_id: ObjectId) -> str:
    job = await db.indexing_jobs.find_one(
        {"repository_id": repository_object_id, "status": "completed", "commit_id": {"$type": "string"}},
        sort=[("completed_at", -1)],
        projection={"commit_id": 1},
    )
    if not job:
        raise IndexingError(409, "Ingest this repository successfully before indexing its chunks")
    return job["commit_id"]


async def index_repository_chunks(
    db,
    milvus: AsyncMilvusClient | None,
    repository_id: str,
    commit_id: str | None = None,
) -> dict:
    if milvus is None:
        raise MilvusConfigurationError(
            "Milvus is not configured or unavailable. Set MILVUS_URI and MILVUS_TOKEN, then restart the backend."
        )
    if not ObjectId.is_valid(repository_id):
        raise IndexingError(400, "Invalid repository ID")
    repository_object_id = ObjectId(repository_id)
    repository = await db.repositories.find_one({"_id": repository_object_id, "user_id": DEV_USER_ID})
    if repository is None:
        raise IndexingError(404, "Repository not found")
    if commit_id is None:
        commit_id = await _latest_completed_commit(db, repository_object_id)
    else:
        completed_job = await db.indexing_jobs.find_one({
            "repository_id": repository_object_id,
            "commit_id": commit_id,
            "status": "completed",
        })
        # Older/mismatched job records must not make already persisted chunks
        # unindexable. Chunk repo_id is intentionally stored as a string, while
        # indexing_jobs.repository_id is a BSON ObjectId; verify both chunk keys
        # exactly before treating the commit as ingested.
        matching_chunk = await db.repository_chunks.find_one(
            {"repo_id": repository_id, "commit_id": commit_id},
            projection={"_id": 1},
        )
        if not completed_job and matching_chunk is None:
            raise IndexingError(404, "No completed ingestion exists for this commit")

    collection = db.repository_chunks
    stats = {"claimed": 0, "indexed": 0, "skipped": 0, "failed": 0, "batches": 0}
    model_version = embedding_service.model_version
    cursor = collection.find(_candidate_query(repository_id, commit_id)).sort("_id", 1)

    async for candidate in cursor:
        lease_id = str(uuid.uuid4())
        claimed = await _claim_chunk(collection, candidate, lease_id, datetime.now(timezone.utc))
        if claimed is None:
            stats["skipped"] += 1
            continue
        stats["claimed"] += 1
        batch = [claimed]
        try:
            # Fill a bounded batch from the cursor; each document is claimed atomically.
            for next_candidate in await _next_candidates(cursor, settings.INDEXING_BATCH_SIZE - 1):
                next_lease_id = lease_id
                next_claim = await _claim_chunk(
                    collection, next_candidate, next_lease_id, datetime.now(timezone.utc)
                )
                if next_claim is not None:
                    batch.append(next_claim)
                    stats["claimed"] += 1
                else:
                    stats["skipped"] += 1

            texts = [chunk["content"] for chunk in batch]
            vectors = await embedding_service.embed_texts(texts)
            if len(vectors) != len(batch) or any(len(vector) != VECTOR_SIZE for vector in vectors):
                raise ValueError("Embedding service returned a mismatched vector batch")

            points = []
            point_ids: dict[str, str] = {}
            for chunk, vector in zip(batch, vectors):
                point_id = _point_id(chunk["chunk_id"])
                point_ids[chunk["chunk_id"]] = point_id
                payload = {
                    key: chunk.get(key)
                    for key in (
                        "chunk_id", "repo_id", "commit_id", "file_path", "language",
                        "symbol_name", "symbol_type", "parent_symbol", "start_line", "end_line", "content",
                    )
                }
                points.append({
                    "id": point_id,
                    **{key: (value if value is not None else "") for key, value in payload.items()
                       if key not in ("repo_id", "commit_id", "start_line", "end_line")},
                    "repo_id": str(payload["repo_id"]),
                    "commit_id": str(payload["commit_id"]),
                    "start_line": int(payload["start_line"]),
                    "end_line": int(payload["end_line"]),
                    VECTOR_FIELD: vector,
                })

            response = await milvus.upsert(
                collection_name=COLLECTION_NAME,
                data=points,
            )
            upserted = response.get("upsert_count") if isinstance(response, dict) else None
            if upserted != len(points):
                raise RuntimeError("Milvus did not confirm every vector upsert")
            marked = await _mark_indexed(collection, batch, point_ids, lease_id)
            stats["indexed"] += marked
            stats["batches"] += 1
            if marked != len(batch):
                stats["failed"] += len(batch) - marked
                logger.warning("Some indexed chunks lost their lease before status update")
            from app.retrieval.bm25_search import invalidate_repository_cache
            invalidate_repository_cache(repository_id, commit_id)
        except Exception as error:
            stats["failed"] += len(batch)
            try:
                await _mark_failed(collection, batch, lease_id, type(error).__name__)
            except PyMongoError:
                logger.exception("Could not persist vector indexing failure status")
            logger.error("Vector indexing batch failed (%s)", type(error).__name__)
            if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt)):
                raise

    return {
        "success": stats["failed"] == 0,
        "status": "completed_with_errors" if stats["failed"] else "completed",
        "repository_id": repository_id,
        "commit_id": commit_id,
        "embedding_model_version": model_version,
        **stats,
    }


async def _next_candidates(cursor, count: int) -> list[dict]:
    candidates = []
    for _ in range(count):
        try:
            candidates.append(await cursor.__anext__())
        except StopAsyncIteration:
            break
    return candidates
