import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from bson import ObjectId
from fastapi import HTTPException
from pymongo.errors import PyMongoError

from app.api.v1.endpoints.repositories import get_repositories
from app.api.v1.endpoints.ingestion import start_repository_ingestion


def run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Fake database coroutine unexpectedly suspended")


class FakeCursor:
    def __init__(self, documents):
        self.documents = documents
        self.sort_args = None
        self.index = 0

    def sort(self, field, direction):
        self.sort_args = (field, direction)
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.documents):
            raise StopAsyncIteration
        document = self.documents[self.index]
        self.index += 1
        return document.copy()


class FakeAsyncRows:
    def __init__(self, documents):
        self.documents = documents
        self.index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.index >= len(self.documents):
            raise StopAsyncIteration
        item = self.documents[self.index]
        self.index += 1
        return item


class FakeIndexingJobs:
    def __init__(self, document=None):
        self.document = document

    async def find_one(self, query, sort=None, projection=None):
        return self.document


class FakeChunkCollection:
    def __init__(self, status_counts=None):
        self.status_counts = status_counts or []
        self.pipeline = None

    async def aggregate(self, pipeline):
        self.pipeline = pipeline
        return FakeAsyncRows(self.status_counts)


class FakeRepositoryCollection:
    def __init__(self, documents=None, error=None):
        self.documents = documents or []
        self.error = error
        self.cursor = FakeCursor(self.documents)
        self.query = None
        self.projection = None
        self.lookup = None

    def find(self, query, projection):
        if self.error:
            raise self.error
        self.query = query
        self.projection = projection
        return self.cursor

    async def find_one(self, query):
        self.lookup = query
        return None


def fake_request(collection):
    db = SimpleNamespace(
        repositories=collection,
        indexing_jobs=FakeIndexingJobs(),
        repository_chunks=FakeChunkCollection(),
    )
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=db)))


class RepositoryEndpointTests(unittest.TestCase):
    def test_get_returns_empty_list_for_empty_database(self):
        collection = FakeRepositoryCollection()
        result = run_immediate(get_repositories(fake_request(collection)))
        self.assertEqual(result, [])
        self.assertEqual(collection.query, {"user_id": "dev-user"})
        self.assertEqual(collection.cursor.sort_args, ("connected_at", -1))

    def test_get_serializes_id_and_excludes_raw_mongodb_id(self):
        object_id = ObjectId()
        connected_at = datetime.now(timezone.utc)
        collection = FakeRepositoryCollection([{
            "_id": object_id,
            "user_id": "dev-user",
            "private": False,
            "name": "sample",
            "connected_at": connected_at,
        }])
        result = run_immediate(get_repositories(fake_request(collection)))
        self.assertEqual(result[0]["id"], str(object_id))
        self.assertNotIn("_id", result[0])
        self.assertNotIn("user_id", result[0])
        self.assertEqual(result[0]["connection_status"], "connected")
        self.assertEqual(result[0]["visibility"], "public")
        self.assertEqual(result[0]["indexing_status"], "not_indexed")

    def test_get_derives_indexing_state_from_latest_commit_chunks(self):
        object_id = ObjectId()
        commit_id = "a" * 40
        repository_collection = FakeRepositoryCollection([{
            "_id": object_id,
            "user_id": "dev-user",
            "full_name": "owner/repo",
            "default_branch": "main",
        }])
        db = SimpleNamespace(
            repositories=repository_collection,
            indexing_jobs=FakeIndexingJobs({"commit_id": commit_id, "status": "completed"}),
            repository_chunks=FakeChunkCollection([{"_id": "indexed", "count": 3}]),
        )
        result = run_immediate(get_repositories(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=db)))))
        self.assertEqual(result[0]["full_name"], "owner/repo")
        self.assertEqual(result[0]["default_branch"], "main")
        self.assertEqual(result[0]["indexing_status"], "indexed")
        self.assertEqual(result[0]["indexed_commit_id"], commit_id)

    def test_get_returns_service_unavailable_on_database_error(self):
        collection = FakeRepositoryCollection(error=PyMongoError("database unavailable"))
        with self.assertRaises(HTTPException) as raised:
            run_immediate(get_repositories(fake_request(collection)))
        self.assertEqual(raised.exception.status_code, 503)

    def test_ingest_rejects_invalid_and_unknown_repository_ids(self):
        collection = FakeRepositoryCollection()
        with self.assertRaises(HTTPException) as invalid:
            run_immediate(start_repository_ingestion("invalid-id", fake_request(collection)))
        self.assertEqual(invalid.exception.status_code, 400)

        with self.assertRaises(HTTPException) as missing:
            run_immediate(start_repository_ingestion(str(ObjectId()), fake_request(collection)))
        self.assertEqual(missing.exception.status_code, 404)
        self.assertEqual(collection.lookup["user_id"], "dev-user")


if __name__ == "__main__":
    unittest.main()
