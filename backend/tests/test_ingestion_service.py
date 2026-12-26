import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bson import ObjectId

from app.ingestion.repository_loader import RepositorySnapshot
from app.services.ingestion_service import ingest_repository


def run_immediate(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value


class FakeRepositories:
    def __init__(self, document):
        self.document = document

    async def find_one(self, query):
        return self.document if query["_id"] == self.document["_id"] else None


class FakeJobs:
    def __init__(self):
        self.document = None

    async def find_one(self, query):
        if self.document and all(self.document.get(key) == value for key, value in query.items()):
            return self.document
        return None

    async def insert_one(self, document):
        self.document = {**document, "_id": ObjectId()}
        return SimpleNamespace(inserted_id=self.document["_id"])

    async def update_one(self, query, update):
        if self.document and query.get("_id") == self.document["_id"]:
            self.document.update(update.get("$set", {}))
            for key in update.get("$unset", {}):
                self.document.pop(key, None)


class FakeChunks:
    def __init__(self):
        self.operations = []

    async def bulk_write(self, operations, ordered=False):
        self.operations.extend(operations)
        first = len(self.operations) - len(operations)
        return SimpleNamespace(upserted_ids={first + index: str(index) for index in range(len(operations))})


class IngestionServiceTests(unittest.TestCase):
    def test_persists_chunks_job_statistics_and_skips_completed_commit(self):
        repository_id = str(ObjectId())
        repository = {
            "_id": ObjectId(repository_id), "user_id": "dev-user", "private": False,
            "owner_login": "owner", "name": "repo", "default_branch": "main",
        }
        jobs, chunks = FakeJobs(), FakeChunks()
        db = SimpleNamespace(repositories=FakeRepositories(repository), indexing_jobs=jobs,
                             repository_chunks=chunks)

        async def files(*args, **kwargs):
            stats = args[3]
            stats.total_files_found = 1
            stats.files_included = 1
            yield {"path": "src/app.py", "content": "def greet():\n    return 'hi'\n", "size": 29}

        async def no_thread(function, *args):
            return function(*args)

        with patch("app.services.ingestion_service.resolve_repository_snapshot",
                   return_value=RepositorySnapshot("commit-1", "tree-1")), \
             patch("app.services.ingestion_service.iter_repository_files", side_effect=files), \
             patch("app.services.ingestion_service.asyncio.to_thread", side_effect=no_thread):
            result = run_immediate(ingest_repository(db, repository_id))
            repeated = run_immediate(ingest_repository(db, repository_id))

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["commit_id"], "commit-1")
        self.assertEqual(result["processed_files"], 1)
        self.assertEqual(result["parser_successes"], 1)
        self.assertEqual(result["symbols_extracted"], 1)
        self.assertGreater(result["total_chunks"], 0)
        self.assertEqual(result["chunks_generated"], result["total_chunks"])
        self.assertEqual(result["chunks_inserted"], result["total_chunks"])
        self.assertEqual(result["chunks_skipped"], 0)
        self.assertEqual(result["per_file_chunks"][0]["file_path"], "src/app.py")
        self.assertEqual(result["per_file_chunks"][0]["chunks_generated"], result["total_chunks"])
        self.assertEqual(len(chunks.operations), result["total_chunks"])
        self.assertEqual(jobs.document["status"], "completed")
        self.assertEqual(jobs.document["files_included"], 1)

        self.assertTrue(repeated["already_ingested"])
        self.assertEqual(len(chunks.operations), result["total_chunks"])

    def test_partial_failure_persists_diagnostics_for_safe_retry(self):
        repository_id = str(ObjectId())
        repository = {
            "_id": ObjectId(repository_id), "user_id": "dev-user", "private": False,
            "owner_login": "owner", "name": "repo", "default_branch": "main",
        }
        jobs, chunks = FakeJobs(), FakeChunks()
        db = SimpleNamespace(repositories=FakeRepositories(repository), indexing_jobs=jobs,
                             repository_chunks=chunks)

        async def files(*args, **kwargs):
            stats = args[3]
            stats.total_files_found = 2
            stats.supported_files = 2
            stats.files_accepted = 2
            stats.files_downloaded = 1
            stats.files_included = 1
            yield {"path": "src/app.py", "content": "def greet():\n    return 'hi'\n", "size": 29}
            raise RuntimeError("simulated GitHub transport interruption")

        async def no_thread(function, *args):
            return function(*args)

        with patch("app.services.ingestion_service.resolve_repository_snapshot",
                   return_value=RepositorySnapshot("commit-2", "tree-2")), \
             patch("app.services.ingestion_service.iter_repository_files", side_effect=files), \
             patch("app.services.ingestion_service.asyncio.to_thread", side_effect=no_thread):
            with self.assertRaises(RuntimeError):
                run_immediate(ingest_repository(db, repository_id))

        self.assertEqual(jobs.document["status"], "failed")
        self.assertEqual(jobs.document["total_files_found"], 2)
        self.assertGreater(jobs.document["chunks_generated"], 0)
        self.assertEqual(jobs.document["chunks_failed"], jobs.document["chunks_generated"])
        self.assertEqual(jobs.document["per_file_chunks"][0]["file_path"], "src/app.py")
        self.assertEqual(jobs.document["per_file_chunks"][0]["chunks_failed"], jobs.document["chunks_generated"])
        self.assertEqual(chunks.operations, [])


if __name__ == "__main__":
    unittest.main()
