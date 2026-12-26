"""Coordinate commit-pinned repository loading, chunking, and persistence."""

import asyncio
import hashlib
from datetime import datetime, timezone

from bson import ObjectId
from pymongo import UpdateOne
from pymongo.errors import DuplicateKeyError

from app.ingestion.chunker import chunk_file, get_chunk_settings, resolve_file_language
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


async def _write_batch(collection, chunks: list[RepositoryChunk]) -> dict[str, dict[str, int]]:
    if not chunks:
        return {}
    operations = [
        UpdateOne(
            {"chunk_id": chunk.chunk_id},
            {"$setOnInsert": chunk.model_dump(mode="python")},
            upsert=True,
        )
        for chunk in chunks
    ]
    result = await collection.bulk_write(operations, ordered=False)
    inserted_indexes = set(result.upserted_ids)
    counts: dict[str, dict[str, int]] = {}
    for index, chunk in enumerate(chunks):
        file_counts = counts.setdefault(chunk.file_path, {"inserted": 0, "skipped": 0})
        file_counts["inserted" if index in inserted_indexes else "skipped"] += 1
    return counts


def _merge_file_write_counts(file_counts: dict[str, dict], batch_counts: dict[str, dict[str, int]]) -> tuple[int, int]:
    inserted = skipped = 0
    for path, counts in batch_counts.items():
        record = file_counts[path]
        record["chunks_inserted"] += counts["inserted"]
        record["chunks_skipped"] += counts["skipped"]
        inserted += counts["inserted"]
        skipped += counts["skipped"]
    return inserted, skipped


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
    processed_files = 0
    failed_processing_files = 0
    parser_successes = 0
    parser_failures = 0
    parser_fallback_files = 0
    symbols_extracted = 0
    chunks_generated = 0
    chunks_inserted = 0
    chunks_skipped = 0
    failed_file_records: list[dict[str, str]] = []
    per_file_chunks: list[dict] = []
    file_counts: dict[str, dict] = {}
    batch: list[RepositoryChunk] = []
    max_lines, overlap_lines = get_chunk_settings()

    try:
        async for repository_file in iter_repository_files(owner, name, branch, stats, snapshot=snapshot):
            path = str(repository_file["path"])
            content = str(repository_file["content"])
            file_record = {
                "file_path": path,
                "language": "text",
                "parser_status": "pending",
                "symbols_extracted": 0,
                "chunks_generated": 0,
                "chunks_inserted": 0,
                "chunks_skipped": 0,
                "chunks_failed": 0,
            }
            file_counts[path] = file_record
            per_file_chunks.append(file_record)
            try:
                extraction = await asyncio.to_thread(extract_symbols, path, content)
                drafts = chunk_file(path, content, extraction, max_lines, overlap_lines)
                file_record["language"] = resolve_file_language(path, extraction.language)
                file_record["symbols_extracted"] = len(extraction.symbols)
                symbols_extracted += len(extraction.symbols)
                if extraction.language is None:
                    file_record["parser_status"] = "fallback"
                    parser_fallback_files += 1
                elif extraction.parse_error:
                    file_record["parser_status"] = "fallback_after_parser_error"
                    parser_failures += 1
                else:
                    file_record["parser_status"] = "success"
                    parser_successes += 1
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
                file_record["chunks_generated"] = len(drafts)
                chunks_generated += len(drafts)
                processed_files += 1
            except Exception as error:
                failed_processing_files += 1
                file_record["parser_status"] = "failed"
                # Store only a path and error class; never persist exception text or file content.
                if len(failed_file_records) < MAX_FAILED_FILE_RECORDS:
                    failed_file_records.append({"file_path": path, "error_type": type(error).__name__})
                continue
            if len(batch) >= BATCH_SIZE:
                written = await _write_batch(db.repository_chunks, batch)
                inserted, skipped = _merge_file_write_counts(file_counts, written)
                chunks_inserted += inserted
                chunks_skipped += skipped
                batch.clear()
        if batch:
            written = await _write_batch(db.repository_chunks, batch)
            inserted, skipped = _merge_file_write_counts(file_counts, written)
            chunks_inserted += inserted
            chunks_skipped += skipped
            batch.clear()

        failed_file_count = stats.failed_files + failed_processing_files
        final = {
            "status": "completed",
            "commit_id": snapshot.commit_id,
            "total_files": stats.total_files_found,
            "total_files_found": stats.total_files_found,
            "supported_files": stats.supported_files,
            "files_accepted": stats.files_accepted,
            "files_downloaded": stats.files_downloaded,
            "filtered_files": stats.files_excluded,
            "files_excluded": stats.files_excluded,
            "excluded_by_reason": stats.excluded_by_reason or {},
            "files_included": stats.files_included,
            "processed_files": processed_files,
            "parser_successes": parser_successes,
            "parser_failures": parser_failures,
            "parser_fallback_files": parser_fallback_files,
            "symbols_extracted": symbols_extracted,
            "total_chunks": chunks_generated,
            "chunks_generated": chunks_generated,
            "chunks_inserted": chunks_inserted,
            "chunks_skipped": chunks_skipped,
            "chunks_failed": 0,
            "per_file_chunks": per_file_chunks,
            "failed_files": failed_file_count,
            "failed_file_records": failed_file_records,
            "completed_at": datetime.now(timezone.utc),
        }
        await db.indexing_jobs.update_one({"_id": job_id}, {"$set": final})
        return {"message": "Repository ingestion completed", "repository_id": repository_id, **final,
                "already_ingested": False}
    except Exception as error:
        # A transport failure can interrupt the iterator after earlier files
        # have generated chunks. Persist the counters and pending batch so a
        # failed job remains diagnosable and safe to retry.
        pending_chunk_count = len(batch)
        for chunk in batch:
            if chunk.file_path in file_counts:
                file_counts[chunk.file_path]["chunks_failed"] += 1
        failure_stats = {
            "status": "failed",
            "failed_at": datetime.now(timezone.utc),
            "error_type": type(error).__name__,
            "total_files": stats.total_files_found,
            "total_files_found": stats.total_files_found,
            "supported_files": stats.supported_files,
            "files_accepted": stats.files_accepted,
            "files_downloaded": stats.files_downloaded,
            "filtered_files": stats.files_excluded,
            "files_excluded": stats.files_excluded,
            "excluded_by_reason": stats.excluded_by_reason or {},
            "files_included": stats.files_included,
            "processed_files": processed_files,
            "parser_successes": parser_successes,
            "parser_failures": parser_failures,
            "parser_fallback_files": parser_fallback_files,
            "symbols_extracted": symbols_extracted,
            "total_chunks": chunks_generated,
            "chunks_generated": chunks_generated,
            "chunks_inserted": chunks_inserted,
            "chunks_skipped": chunks_skipped,
            "chunks_failed": pending_chunk_count,
            "failed_files": stats.failed_files + failed_processing_files,
            "failed_file_records": failed_file_records,
            "per_file_chunks": per_file_chunks,
        }
        await db.indexing_jobs.update_one(
            {"_id": job_id},
            {"$set": failure_stats},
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
        "supported_files": job.get("supported_files", 0),
        "files_accepted": job.get("files_accepted", job.get("files_included", 0)),
        "files_downloaded": job.get("files_downloaded", job.get("files_included", 0)),
        "filtered_files": job.get("filtered_files", 0),
        "files_excluded": job.get("filtered_files", 0),
        "excluded_by_reason": job.get("excluded_by_reason", {}),
        "files_included": job.get("files_included", job.get("processed_files", 0)),
        "processed_files": job.get("processed_files", 0),
        "parser_successes": job.get("parser_successes", 0),
        "parser_failures": job.get("parser_failures", 0),
        "parser_fallback_files": job.get("parser_fallback_files", 0),
        "symbols_extracted": job.get("symbols_extracted", 0),
        "total_chunks": job.get("total_chunks", 0),
        "chunks_generated": job.get("chunks_generated", job.get("total_chunks", 0)),
        "chunks_inserted": job.get("chunks_inserted", 0),
        "chunks_skipped": job.get("chunks_skipped", 0),
        "chunks_failed": job.get("chunks_failed", 0),
        "per_file_chunks": job.get("per_file_chunks", []),
        "failed_files": job.get("failed_files", 0),
        "already_ingested": already_ingested,
    }
