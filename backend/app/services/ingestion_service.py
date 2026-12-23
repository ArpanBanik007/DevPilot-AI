"""Coordinate commit-pinned repository loading, chunking, and persistence."""

import asyncio
import hashlib
from datetime import datetime, timezone

from bson import ObjectId
from pymongo import UpdateOne
from pymongo.errors import DuplicateKeyError

from app.ingestion.chunker import chunk_file, get_chunk_settings
from app.ingestion.repository_loader import (
    GitHubIngestionError,
    RepositoryFileStats,
    iter_repository_files,
    resolve_repository_snapshot,
)
from app.ingestion.symbol_extractor import extract_symbols
from app.schemas.chunk import RepositoryChunk
from app.services.repository_service import DEV_USER_ID

BATCH_SIZE = 100
MAX_FAILED_FILE_RECORDS = 100


class IngestionServiceError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _stable_chunk_id(repo_id: str, commit_id: str, file_path: str, draft) -> str:
    values = (
        repo_id, commit_id, file_path, draft.symbol_type,
        draft.symbol_name or "", draft.parent_symbol or "",
        str(draft.start_line), str(draft.end_line), draft.content,
    )
    return hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()


async def _write_batch(collection, chunks: list[RepositoryChunk]) -> None:
    if not chunks:
        return
    operations = [
        UpdateOne(
            {"chunk_id": chunk.chunk_id},
            {"$setOnInsert": chunk.model_dump(mode="python")},
            upsert=True,
        )
        for chunk in chunks
    ]
    await collection.bulk_write(operations, ordered=False)


async def ingest_repository(db, repository_id: str) -> dict:
    if not ObjectId.is_valid(repository_id):
        raise IngestionServiceError(400, "Invalid repository ID")
    object_id = ObjectId(repository_id)

    repository = await db.repositories.find_one({"_id": object_id, "user_id": DEV_USER_ID})
    if repository is None:
        raise IngestionServiceError(404, "Repository not found")
    if repository.get("private"):
        raise IngestionServiceError(403, "Only public repositories can be ingested")

    owner, name, branch = (
        repository.get("owner_login"), repository.get("name"), repository.get("default_branch")
    )
    if not all(isinstance(value, str) and value for value in (owner, name, branch)):
        raise IngestionServiceError(422, "Repository metadata is incomplete")

    try:
        snapshot = await resolve_repository_snapshot(owner, name, branch)
    except GitHubIngestionError:
        raise

    now = datetime.now(timezone.utc)
    job_key = {"repository_id": object_id, "commit_id": snapshot.commit_id}
    job = await db.indexing_jobs.find_one(job_key)
    if job and job.get("status") == "completed":
        return _result(repository_id, job, already_ingested=True)
    if job and job.get("status") == "processing":
        raise IngestionServiceError(409, "Ingestion for this repository commit is already running")

    if job:
        await db.indexing_jobs.update_one(
            {"_id": job["_id"]},
            {"$set": {"status": "processing", "started_at": now, "updated_at": now},
             "$unset": {"error": "", "completed_at": ""}},
        )
        job_id = job["_id"]
    else:
        try:
            inserted = await db.indexing_jobs.insert_one({
                **job_key,
                "user_id": DEV_USER_ID,
                "status": "processing",
                "started_at": now,
                "created_at": now,
                "total_files": 0,
                "filtered_files": 0,
                "processed_files": 0,
                "total_chunks": 0,
                "failed_files": 0,
            })
            job_id = inserted.inserted_id
        except DuplicateKeyError as error:
            raise IngestionServiceError(409, "Ingestion for this repository commit is already running") from error

    stats = RepositoryFileStats()
    chunks_written = 0
    processed_files = 0
    failed_processing_files = 0
    failed_file_records: list[dict[str, str]] = []
    batch: list[RepositoryChunk] = []
    max_lines, overlap_lines = get_chunk_settings()

    try:
        async for repository_file in iter_repository_files(owner, name, branch, stats, snapshot=snapshot):
            path = str(repository_file["path"])
            content = str(repository_file["content"])
            try:
                extraction = await asyncio.to_thread(extract_symbols, path, content)
                drafts = chunk_file(path, content, extraction, max_lines, overlap_lines)
                for draft in drafts:
                    chunk = RepositoryChunk(
                        chunk_id=_stable_chunk_id(repository_id, snapshot.commit_id, path, draft),
                        repo_id=repository_id,
                        commit_id=snapshot.commit_id,
                        file_path=path,
                        symbol_name=draft.symbol_name,
                        symbol_type=draft.symbol_type,
                        parent_symbol=draft.parent_symbol,
                        start_line=draft.start_line,
                        end_line=draft.end_line,
                        language=draft.language,
                        content=draft.content,
                    )
                    batch.append(chunk)
                processed_files += 1
            except Exception as error:
                failed_processing_files += 1
                # Store only a path and error class; never persist exception text or file content.
                if len(failed_file_records) < MAX_FAILED_FILE_RECORDS:
                    failed_file_records.append({"file_path": path, "error_type": type(error).__name__})
                continue
            if len(batch) >= BATCH_SIZE:
                await _write_batch(db.repository_chunks, batch)
                chunks_written += len(batch)
                batch.clear()
        if batch:
            await _write_batch(db.repository_chunks, batch)
            chunks_written += len(batch)
            batch.clear()

        failed_file_count = stats.failed_files + failed_processing_files
        final = {
            "status": "completed",
            "commit_id": snapshot.commit_id,
            "total_files": stats.total_files_found,
            "total_files_found": stats.total_files_found,
            "filtered_files": stats.files_excluded,
            "files_excluded": stats.files_excluded,
            "files_included": stats.files_included,
            "processed_files": processed_files,
            "total_chunks": chunks_written,
            "failed_files": failed_file_count,
            "failed_file_records": failed_file_records,
            "completed_at": datetime.now(timezone.utc),
        }
        await db.indexing_jobs.update_one({"_id": job_id}, {"$set": final})
        return {"message": "Repository ingestion completed", "repository_id": repository_id, **final,
                "already_ingested": False}
    except Exception as error:
        await db.indexing_jobs.update_one(
            {"_id": job_id},
            {"$set": {"status": "failed", "failed_at": datetime.now(timezone.utc),
                      "error_type": type(error).__name__}},
        )
        raise


def _result(repository_id: str, job: dict, already_ingested: bool) -> dict:
    return {
        "message": "Repository commit was already ingested" if already_ingested else "Repository ingestion completed",
        "repository_id": repository_id,
        "commit_id": job.get("commit_id"),
        "status": job.get("status", "completed"),
        "total_files": job.get("total_files", 0),
        "total_files_found": job.get("total_files", 0),
        "filtered_files": job.get("filtered_files", 0),
        "files_excluded": job.get("filtered_files", 0),
        "files_included": job.get("files_included", job.get("processed_files", 0)),
        "processed_files": job.get("processed_files", 0),
        "total_chunks": job.get("total_chunks", 0),
        "failed_files": job.get("failed_files", 0),
        "already_ingested": already_ingested,
    }
