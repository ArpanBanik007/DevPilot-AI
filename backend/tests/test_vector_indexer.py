import asyncio
import copy
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock, patch

from bson import ObjectId

import app.indexing.vector_indexer as vector_indexer
from app.db.milvus import MilvusConfigurationError
from app.indexing.vector_indexer import _claim_chunk, index_repository_chunks


def matches(document, query):
    for key, expected in query.items():
        if key == "$or":
            if not any(matches(document, branch) for branch in expected):
                return False
        elif isinstance(expected, dict):
            value = document.get(key)
            if "$exists" in expected and ((key in document) != expected["$exists"]):
                return False
            if "$lte" in expected and (value is None or value > expected["$lte"]):
                return False
            if "$lt" in expected and (value is None or value >= expected["$lt"]):
                return False
            if "$ne" in expected and value == expected["$ne"]:
                return False
            if "$in" in expected and value not in expected["$in"]:
                return False
        elif document.get(key) != expected:
            return False
    return True


def run_immediate(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Coroutine unexpectedly yielded")


def run_interleaved(coroutines):
    pending = list(coroutines)
    results = []
    while pending:
        next_round = []
        for coroutine in pending:
            try:
                coroutine.send(None)
                next_round.append(coroutine)
            except StopIteration as completed:
                results.append(completed.value)
        pending = next_round
    return results


class FakeCursor:
    def __init__(self, docs):
        self.docs = docs
        self.position = 0

    def sort(self, *args):
        self.docs.sort(key=lambda doc: str(doc.get("_id")))
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.position >= len(self.docs):
            raise StopAsyncIteration
        doc = copy.deepcopy(self.docs[self.position])
        self.position += 1
        return doc


class FakeChunks:
    def __init__(self, docs, fail_first_bulk=False, interleave_claims=False):
        self.docs = docs
        self.fail_first_indexed_write = fail_first_bulk
        self.interleave_claims = interleave_claims
        self.claim_lock = asyncio.Lock()

    def find(self, query, projection=None):
        return FakeCursor([doc for doc in self.docs if matches(doc, query)])

    async def find_one(self, query, projection=None):
        for doc in self.docs:
            if matches(doc, query):
                return {"_id": doc["_id"]}
        return None

    async def find_one_and_update(self, query, update, return_document=None):
        if self.interleave_claims:
            await asyncio.sleep(0)
        async with self.claim_lock:
            for doc in self.docs:
                if matches(doc, query):
                    doc.update(update.get("$set", {}))
                    for key in update.get("$unset", {}):
                        doc.pop(key, None)
                    for key, amount in update.get("$inc", {}).items():
                        doc[key] = doc.get(key, 0) + amount
                    return copy.deepcopy(doc)
        return None

    async def bulk_write(self, operations, ordered=False):
        if self.fail_first_indexed_write and any(
            operation._doc.get("$set", {}).get("indexing_status") == "indexed"
            for operation in operations
        ):
            self.fail_first_indexed_write = False
            raise RuntimeError("simulated Mongo write failure")
        modified = 0
        for operation in operations:
            query, update = operation._filter, operation._doc
            for doc in self.docs:
                if matches(doc, query):
                    doc.update(update.get("$set", {}))
                    for key in update.get("$unset", {}):
                        doc.pop(key, None)
                    modified += 1
                    break
        return SimpleNamespace(modified_count=modified)


class FakeDb:
    def __init__(self, chunk_collection, repository_id):
        self.repository_chunks = chunk_collection
        self.repositories = SimpleNamespace(find_one=AsyncMock(return_value={"_id": ObjectId(repository_id)}))
        self.indexing_jobs = SimpleNamespace(find_one=AsyncMock(return_value={"commit_id": "commit-1"}))


def make_chunk(repository_id, **extra):
    return {
        "_id": ObjectId(), "chunk_id": "a" * 64, "repo_id": repository_id,
        "commit_id": "commit-1", "file_path": "src/auth.py", "language": "python",
        "symbol_name": "verifyCredentials", "symbol_type": "function", "parent_symbol": None,
        "start_line": 1, "end_line": 2, "content": "def verifyCredentials():\n return True",
        **extra,
    }


class VectorIndexerTests(unittest.TestCase):
    def test_missing_milvus_configuration_is_reported(self):
        with self.assertRaises(MilvusConfigurationError):
            run_immediate(index_repository_chunks(SimpleNamespace(), None, str(ObjectId())))

    def test_indexes_exact_commit_chunks_when_completed_job_is_missing(self):
        repo_id = str(ObjectId())
        collection = FakeChunks([make_chunk(repo_id)])
        db = FakeDb(collection, repo_id)
        db.indexing_jobs.find_one.return_value = None
        milvus = SimpleNamespace(upsert=AsyncMock(return_value={"upsert_count": 1}))
        with patch("app.indexing.vector_indexer.embedding_service.embed_texts",
                   new=AsyncMock(return_value=[[0.0] * 384])):
            result = run_immediate(index_repository_chunks(db, milvus, repo_id, "commit-1"))
        self.assertTrue(result["success"])
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(collection.docs[0]["indexing_status"], "indexed")

    def test_does_not_use_chunks_from_another_commit_as_ingestion_evidence(self):
        repo_id = str(ObjectId())
        collection = FakeChunks([make_chunk(repo_id)])
        db = FakeDb(collection, repo_id)
        db.indexing_jobs.find_one.return_value = None
        milvus = SimpleNamespace(upsert=AsyncMock())
        with self.assertRaisesRegex(vector_indexer.IndexingError,
                                    "No completed ingestion exists for this commit"):
            run_immediate(index_repository_chunks(db, milvus, repo_id, "different-commit"))
        milvus.upsert.assert_not_awaited()

    def test_atomic_claim_allows_only_one_concurrent_worker(self):
        repo_id = str(ObjectId())
        chunk = make_chunk(repo_id)
        collection = FakeChunks([chunk])
        now = datetime.now(timezone.utc)

        collection.interleave_claims = True
        claimed = run_interleaved([
            _claim_chunk(collection, copy.deepcopy(chunk), "lease-a", now),
            _claim_chunk(collection, copy.deepcopy(chunk), "lease-b", now),
        ])
        self.assertEqual(sum(item is not None for item in claimed), 1)
        self.assertEqual(collection.docs[0]["indexing_status"], "indexing")

    def test_expired_lease_is_recoverable(self):
        repo_id = str(ObjectId())
        expired = datetime.now(timezone.utc) - timedelta(seconds=10)
        chunk = make_chunk(repo_id, indexing_status="indexing", indexing_lease_expires_at=expired,
                           indexing_lease_id="dead-worker", retry_count=5)
        collection = FakeChunks([chunk])
        claimed = run_immediate(_claim_chunk(collection, copy.deepcopy(chunk), "new-worker",
                                             datetime.now(timezone.utc)))
        self.assertEqual(claimed["indexing_lease_id"], "new-worker")
        self.assertEqual(claimed["retry_count"], 6)

    def test_content_change_is_claimed_for_reindex(self):
        repo_id = str(ObjectId())
        chunk = make_chunk(repo_id, indexing_status="indexed", indexed_content_hash="old-content-hash",
                           content_hash="old-content-hash", embedding_model_version="current-model", retry_count=0)
        collection = FakeChunks([chunk])
        with patch.object(type(vector_indexer.embedding_service), "model_version",
                          new_callable=PropertyMock, return_value="current-model"):
            claimed = run_immediate(_claim_chunk(collection, copy.deepcopy(chunk), "reindex-worker",
                                                 datetime.now(timezone.utc)))
        self.assertEqual(claimed["indexing_status"], "indexing")
        self.assertNotEqual(claimed["content_hash"], "old-content-hash")
        self.assertEqual(claimed["indexing_lease_id"], "reindex-worker")

    def test_model_version_change_is_claimed_for_reindex(self):
        repo_id = str(ObjectId())
        chunk = make_chunk(repo_id, indexing_status="indexed", embedding_model_version="old-model")
        digest = vector_indexer._content_hash(chunk["content"])
        chunk.update(content_hash=digest, indexed_content_hash=digest)
        collection = FakeChunks([chunk])
        with patch.object(type(vector_indexer.embedding_service), "model_version",
                          new_callable=PropertyMock, return_value="new-model"):
            claimed = run_immediate(_claim_chunk(collection, copy.deepcopy(chunk), "reindex-worker",
                                                 datetime.now(timezone.utc)))
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["indexing_status"], "indexing")

    def test_preexisting_vector_index_without_milvus_marker_is_reindexed(self):
        repo_id = str(ObjectId())
        chunk = make_chunk(repo_id, indexing_status="indexed")
        digest = vector_indexer._content_hash(chunk["content"])
        chunk.update(
            content_hash=digest,
            indexed_content_hash=digest,
            embedding_model_version=vector_indexer.embedding_service.model_version,
        )
        collection = FakeChunks([chunk])
        claimed = run_immediate(_claim_chunk(
            collection, copy.deepcopy(chunk), "migration-worker", datetime.now(timezone.utc)
        ))
        self.assertIsNotNone(claimed)
        self.assertEqual(claimed["indexing_status"], "indexing")

    def test_milvus_upsert_failure_marks_claimed_chunk_failed_and_retryable(self):
        repo_id = str(ObjectId())
        collection = FakeChunks([make_chunk(repo_id)])
        db = FakeDb(collection, repo_id)
        milvus = SimpleNamespace(upsert=AsyncMock(side_effect=RuntimeError("Milvus unavailable")))
        with patch("app.indexing.vector_indexer.embedding_service.embed_texts",
                   new=AsyncMock(return_value=[[0.0] * 384])):
            result = run_immediate(index_repository_chunks(db, milvus, repo_id, "commit-1"))
        self.assertFalse(result["success"])
        self.assertEqual(collection.docs[0]["indexing_status"], "failed")
        self.assertEqual(collection.docs[0]["retry_count"], 1)
        self.assertEqual(collection.docs[0]["last_error"], "RuntimeError")

    def test_mongo_status_write_failure_leaves_failed_state_for_safe_retry(self):
        repo_id = str(ObjectId())
        collection = FakeChunks([make_chunk(repo_id)], fail_first_bulk=True)
        db = FakeDb(collection, repo_id)
        milvus = SimpleNamespace(upsert=AsyncMock(return_value={"upsert_count": 1}))
        with patch("app.indexing.vector_indexer.embedding_service.embed_texts",
                   new=AsyncMock(return_value=[[0.0] * 384])):
            first = run_immediate(index_repository_chunks(db, milvus, repo_id, "commit-1"))
            second = run_immediate(index_repository_chunks(db, milvus, repo_id, "commit-1"))
        self.assertFalse(first["success"])
        self.assertTrue(second["success"])
        self.assertEqual(collection.docs[0]["indexing_status"], "indexed")
        self.assertEqual(collection.docs[0]["vector_store"], "milvus")
        self.assertEqual(milvus.upsert.await_count, 2)
        self.assertIn("milvus_point_id", collection.docs[0])


if __name__ == "__main__":
    unittest.main()
