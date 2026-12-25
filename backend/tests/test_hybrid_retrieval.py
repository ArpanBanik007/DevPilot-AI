import asyncio
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.retrieval.bm25_search import bm25_search, invalidate_repository_cache
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.query_processor import process_query
from app.retrieval.vector_search import vector_search


def run_immediate(coroutine):
    try:
        return coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Coroutine unexpectedly yielded")


class Cursor:
    def __init__(self, docs):
        self.docs = docs
        self.position = 0

    def sort(self, *args):
        return self

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.position >= len(self.docs):
            raise StopAsyncIteration
        item = self.docs[self.position]
        self.position += 1
        return item


class ChunkCollection:
    def __init__(self, docs):
        self.docs = docs

    def find(self, query, projection=None):
        return Cursor([
            doc.copy() for doc in self.docs
            if doc["repo_id"] == query["repo_id"] and doc["commit_id"] == query["commit_id"]
        ])


def doc(chunk_id, content, symbol, repo="repo-one", commit="commit-a"):
    return {
        "chunk_id": chunk_id, "repo_id": repo, "commit_id": commit,
        "file_path": "backend/auth.py", "language": "python", "symbol_name": symbol,
        "symbol_type": "function", "parent_symbol": None, "start_line": 1, "end_line": 4,
        "content": content,
    }


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self):
        invalidate_repository_cache("repo-one")

    def tearDown(self):
        invalidate_repository_cache("repo-one")

    def test_query_processor_preserves_code_identifiers(self):
        self.assertEqual(process_query("  Where\n is generateAccessToken(user_id)?  "),
                         "Where is generateAccessToken(user_id)?")

    def test_bm25_returns_exact_identifier_and_filters_repo_commit(self):
        docs = [
            doc("token", "def generateAccessToken(user_id): return sign(user_id)", "generateAccessToken"),
            doc("password", "def verifyCredentials(password): return bcrypt.checkpw(password)",
                "verifyCredentials"),
            doc("other-repo", "def generateAccessToken(): pass", "generateAccessToken", repo="repo-two"),
        ]
        db = SimpleNamespace(repository_chunks=ChunkCollection(docs))
        async def immediate_to_thread(function, *args):
            return function(*args)
        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            result = run_immediate(bm25_search(
                db, "repo-one", "commit-a", datetime.now(timezone.utc),
                "generateAccessToken", 10,
            ))
        self.assertTrue(result)
        self.assertEqual(result[0]["chunk_id"], "token")
        self.assertTrue(all(item["repo_id"] == "repo-one" for item in result))

    def test_bm25_finds_password_question_and_file_path(self):
        docs = [
            doc("auth", "def verifyCredentials(password): return bcrypt.checkpw(password)",
                "verifyCredentials"),
            doc("billing", "def calculateInvoice(total): return total", "calculateInvoice"),
        ]
        docs[0]["file_path"] = "backend/authentication.py"
        db = SimpleNamespace(repository_chunks=ChunkCollection(docs))

        async def immediate_to_thread(function, *args):
            return function(*args)

        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            password_result = run_immediate(bm25_search(
                db, "repo-one", "commit-a", "generation-password", "Where is user password checked?", 5,
            ))
            path_result = run_immediate(bm25_search(
                db, "repo-one", "commit-a", "generation-path", "backend/authentication.py", 5,
            ))
        self.assertEqual(password_result[0]["chunk_id"], "auth")
        self.assertEqual(path_result[0]["chunk_id"], "auth")

    def test_bm25_cache_rebuilds_for_new_ingestion_generation(self):
        docs = [doc("old", "def legacySearch(): pass", "legacySearch")]
        db = SimpleNamespace(repository_chunks=ChunkCollection(docs))
        async def immediate_to_thread(function, *args):
            return function(*args)
        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            first = run_immediate(bm25_search(db, "repo-one", "commit-a", "generation-1", "legacySearch", 5))
            docs.append(doc("new", "def latestSearch(): pass", "latestSearch"))
            second = run_immediate(bm25_search(db, "repo-one", "commit-a", "generation-2", "latestSearch", 5))
        self.assertEqual(first[0]["chunk_id"], "old")
        self.assertEqual(second[0]["chunk_id"], "new")

    def test_rrf_deduplicates_and_keeps_source_ranks_and_scores(self):
        merged = reciprocal_rank_fusion({
            "vector": [{"chunk_id": "same", "score": 0.9}, {"chunk_id": "vector-only", "score": 0.7}],
            "bm25": [{"chunk_id": "same", "score": 12.0}, {"chunk_id": "bm25-only", "score": 5.0}],
        }, rrf_k=60)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["chunk_id"], "same")
        self.assertEqual(set(merged[0]["retrieval_sources"]), {"vector", "bm25"})
        self.assertEqual(merged[0]["source_ranks"], {"vector": 1, "bm25": 1})

    def test_vector_search_sends_repository_and_commit_filters(self):
        hit = {"id": "point-id", "distance": 0.8, "entity": doc("point", "source", "symbol")}
        client = SimpleNamespace(search=AsyncMock(return_value=[[hit]]))
        with patch("app.retrieval.vector_search.embedding_service.embed_text",
                   new=AsyncMock(return_value=[0.0] * 384)):
            result = run_immediate(vector_search(client, "repo-one", "commit-a", "question", 5))
        self.assertEqual(len(result), 1)
        args = client.search.await_args.kwargs
        self.assertEqual(args["filter"], 'repo_id == "repo-one" and commit_id == "commit-a"')
        self.assertEqual(args["anns_field"], "vector")
        self.assertEqual(result[0]["score"], 0.8)

    def test_vector_search_discards_cross_repository_payload(self):
        hit = {"id": "bad", "distance": 0.8, "entity": doc("bad", "source", "symbol", repo="repo-two")}
        client = SimpleNamespace(search=AsyncMock(return_value=[[hit]]))
        with patch("app.retrieval.vector_search.embedding_service.embed_text",
                   new=AsyncMock(return_value=[0.0] * 384)):
            result = run_immediate(vector_search(client, "repo-one", "commit-a", "question", 5))
        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
