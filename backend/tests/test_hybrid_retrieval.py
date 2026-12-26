import asyncio
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.retrieval.bm25_search import bm25_search, invalidate_repository_cache
from app.retrieval.errors import RetrievalServiceError
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.query_processor import analyze_query, process_query
from app.retrieval.vector_search import vector_search
from app.services.retrieval_service import (
    _exact_identifier_matches,
    is_test_file,
    retrieve_repository_chunks,
)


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

    async def find_one(self, query, projection=None):
        for item in self.docs:
            if all(item.get(key) == value for key, value in query.items()):
                return {"chunk_id": item.get("chunk_id")}
        return None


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

    def test_query_analysis_preserves_code_identifiers_and_intent(self):
        features = analyze_query("How is bcrypt.checkpw used in production code?")
        self.assertIn("bcrypt.checkpw", features.identifiers)
        self.assertTrue(features.production_intent)
        test_features = analyze_query("Which tests cover generateAccessToken?")
        self.assertTrue(test_features.test_focused)
        self.assertFalse(test_features.production_intent)

    def test_complete_identifier_matching_rejects_partial_tokens(self):
        item = {
            "content": "bcrypt.checkpw(user_id_extra)",
            "symbol_name": "checkPassword",
            "parent_symbol": None,
            "file_path": "src/authentication.py",
            "language": "python",
            "symbol_type": "function",
        }
        self.assertEqual(_exact_identifier_matches(item, ("bcrypt", "user_id")), ([], []))
        self.assertEqual(
            _exact_identifier_matches(item, ("bcrypt.checkpw", "user_id_extra")),
            (["bcrypt.checkpw", "user_id_extra"], ["content"]),
        )

    def test_exact_identifier_matching_uses_symbol_and_path_metadata(self):
        item = {
            "content": "return token",
            "symbol_name": "generateAccessToken",
            "parent_symbol": "TokenService",
            "file_path": "backend/auth/generateAccessToken.py",
            "language": "python",
            "symbol_type": "function",
        }
        matches, fields = _exact_identifier_matches(item, ("generateAccessToken",))
        self.assertEqual(matches, ["generateAccessToken"])
        self.assertEqual(fields, ["symbol_name", "file_path"])

    def test_test_file_detection_uses_conventional_paths_and_names(self):
        for path in (
            "backend/tests/test_auth.py",
            "backend/test.ts",
            "src/spec.go",
            "src/auth/__tests__/auth.spec.ts",
            "src/auth/auth_test.go",
            "backend/test_auth.py",
        ):
            self.assertTrue(is_test_file(path), path)
        self.assertFalse(is_test_file("backend/app/authentication.py"))

    def test_identifier_only_query_returns_no_semantic_neighbors(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("evidence", "def helper(): pass", "helper", repo=repo_id)]),
        )
        async def immediate_gather(*coroutines):
            return [await coroutine for coroutine in coroutines]
        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=[
                 {**doc("neighbor", "def helper(): pass", "helper", repo=repo_id), "score": 0.8}
             ])), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=[])):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "missingAccessTokenSymbol", commit_id="commit-a"
            ))
        self.assertEqual(result["results"], [])

    def test_exact_identifier_is_labeled_and_keeps_original_rrf_metadata(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("symbol", "def generateAccessToken(): pass",
                                                    "generateAccessToken", repo=repo_id)]),
        )
        candidate = {**doc("symbol", "def generateAccessToken(): pass", "generateAccessToken", repo=repo_id),
                     "score": 0.81}
        async def immediate_gather(*coroutines):
            return [await coroutine for coroutine in coroutines]
        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=[candidate])), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=[candidate])):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "generateAccessToken", commit_id="commit-a"
            ))
        item = result["results"][0]
        self.assertEqual(item["match_type"], "exact_identifier")
        self.assertEqual(item["matched_identifiers"], ["generateAccessToken"])
        self.assertEqual(item["source_ranks"], {"vector": 1, "bm25": 1})
        self.assertEqual(item["source_scores"], {"vector": 0.81, "bm25": 0.81})

    def test_production_intent_demotes_non_exact_test_chunks_only(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("prod", "auth logic", "authenticate", repo=repo_id)]),
        )
        prod = {**doc("prod", "auth logic", "authenticate", repo=repo_id), "score": 0.8}
        test = {**doc("test", "auth test assertions", "test_auth", repo=repo_id),
                "file_path": "backend/tests/test_auth.py", "score": 0.9}
        async def immediate_gather(*coroutines):
            return [await coroutine for coroutine in coroutines]
        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=[test, prod])), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=[])):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "How does authentication work?", commit_id="commit-a"
            ))
        items = {item["chunk_id"]: item for item in result["results"]}
        self.assertEqual(result["results"][0]["chunk_id"], "prod")
        self.assertEqual(items["test"]["quality_adjustments"], [
            "test_file_demoted_for_production_intent"
        ])
        self.assertEqual(items["test"]["retrieval_score"], 1 / 61)

    def test_test_focused_query_does_not_demote_test_results(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("test", "test coverage", "test_auth", repo=repo_id)]),
        )
        candidate = {**doc("test", "test coverage", "test_auth", repo=repo_id),
                     "file_path": "backend/tests/test_auth.py", "score": 0.9}
        async def immediate_gather(*coroutines):
            return [await coroutine for coroutine in coroutines]
        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=[candidate])), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=[])):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "Which tests cover authentication?", commit_id="commit-a"
            ))
        self.assertEqual(result["results"][0]["quality_adjustments"], [])
        self.assertTrue(result["results"][0]["is_test_file"])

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

    def test_bm25_finds_snake_case_and_dotted_identifiers(self):
        docs = [
            doc("snake", "def load_user_profile(): return profile", "load_user_profile"),
            doc("dotted", "def generateAccessToken(): return token",
                "auth.tokens.generateAccessToken"),
        ]
        db = SimpleNamespace(repository_chunks=ChunkCollection(docs))

        async def immediate_to_thread(function, *args):
            return function(*args)

        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            snake_result = run_immediate(bm25_search(
                db, "repo-one", "commit-a", "generation-snake", "load_user_profile", 5,
            ))
            dotted_result = run_immediate(bm25_search(
                db, "repo-one", "commit-a", "generation-dotted", "auth.tokens.generateAccessToken", 5,
            ))
        self.assertEqual(snake_result[0]["chunk_id"], "snake")
        self.assertEqual(dotted_result[0]["chunk_id"], "dotted")

    def test_bm25_returns_empty_for_repository_without_chunks(self):
        db = SimpleNamespace(repository_chunks=ChunkCollection([]))

        async def immediate_to_thread(function, *args):
            return function(*args)

        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            result = run_immediate(
                bm25_search(db, "repo-one", "commit-a", "empty-generation", "missingSymbol", 5)
            )
        self.assertEqual(result, [])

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

    def test_bm25_explicit_invalidation_rebuilds_same_commit_cache(self):
        docs = [doc("old", "def oldSearch(): pass", "oldSearch")]
        db = SimpleNamespace(repository_chunks=ChunkCollection(docs))

        async def immediate_to_thread(function, *args):
            return function(*args)

        with patch("app.retrieval.bm25_search.asyncio.to_thread", new=immediate_to_thread):
            run_immediate(bm25_search(db, "repo-one", "commit-a", "same-generation", "oldSearch", 5))
            docs.append(doc("new", "def freshSearch(): pass", "freshSearch"))
            invalidate_repository_cache("repo-one", "commit-a")
            result = run_immediate(
                bm25_search(db, "repo-one", "commit-a", "same-generation", "freshSearch", 5)
            )
        self.assertEqual(result[0]["chunk_id"], "new")

    def test_rrf_deduplicates_and_keeps_source_ranks_and_scores(self):
        merged = reciprocal_rank_fusion({
            "vector": [{"chunk_id": "same", "score": 0.9}, {"chunk_id": "vector-only", "score": 0.7}],
            "bm25": [{"chunk_id": "same", "score": 12.0}, {"chunk_id": "bm25-only", "score": 5.0}],
        }, rrf_k=60)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[0]["chunk_id"], "same")
        self.assertEqual(set(merged[0]["retrieval_sources"]), {"vector", "bm25"})
        self.assertEqual(merged[0]["source_ranks"], {"vector": 1, "bm25": 1})
        self.assertEqual(len(reciprocal_rank_fusion({"vector": merged}, rrf_k=60, top_k=1)), 1)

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

    def test_vector_search_reports_unavailable_milvus(self):
        with self.assertRaisesRegex(RetrievalServiceError, "Milvus is not configured"):
            run_immediate(vector_search(None, "repo-one", "commit-a", "question", 5))

    def test_retrieval_uses_exact_commit_chunks_when_job_is_missing(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("chunk-a", "def authCheck(): pass", "authCheck", repo=repo_id)]),
        )

        async def immediate_gather(*coroutines):
            results = []
            for coroutine in coroutines:
                results.append(await coroutine)
            return results

        retrieval_candidate = {
            **doc("chunk-a", "def authCheck(): pass", "authCheck", repo=repo_id),
            "score": 0.8,
        }
        vector_results = [retrieval_candidate]
        bm25_results = [{**retrieval_candidate, "score": 2.0}]
        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=vector_results)), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=bm25_results)):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "authCheck", commit_id="commit-a"
            ))
        self.assertEqual(result["commit_id"], "commit-a")
        self.assertEqual(result["results"][0]["chunk_id"], "chunk-a")

    def test_retrieval_rejects_explicit_commit_without_job_or_matching_chunks(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([]),
        )
        with self.assertRaisesRegex(RetrievalServiceError, "No completed ingestion"):
            run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "authCheck", commit_id="commit-a"
            ))

    def test_hybrid_retrieval_returns_empty_success_when_both_searches_find_nothing(self):
        repo_id = "6b281e49308d0cdfd4837a5d"
        db = SimpleNamespace(
            repositories=SimpleNamespace(find_one=AsyncMock(return_value={"_id": repo_id})),
            indexing_jobs=SimpleNamespace(find_one=AsyncMock(return_value=None)),
            repository_chunks=ChunkCollection([doc("evidence", "def helper(): pass", "helper", repo=repo_id)]),
        )

        async def immediate_gather(*coroutines):
            results = []
            for coroutine in coroutines:
                results.append(await coroutine)
            return results

        with patch("app.services.retrieval_service.asyncio.gather", new=immediate_gather), \
             patch("app.services.retrieval_service.vector_search", new=AsyncMock(return_value=[])), \
             patch("app.services.retrieval_service.bm25_search", new=AsyncMock(return_value=[])):
            result = run_immediate(retrieve_repository_chunks(
                db, object(), repo_id, "unmatched symbol", commit_id="commit-a"
            ))
        self.assertTrue(result["success"])
        self.assertEqual(result["results"], [])


if __name__ == "__main__":
    unittest.main()
