from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from bson import ObjectId
from fastapi import HTTPException
from pymongo.errors import DuplicateKeyError

from app.api.v1.endpoints.repositories import add_repository
from app.ingestion.github_connector import GitHubRepositoryError, fetch_github_repository
from app.services.repository_service import (
    RepositoryConnectionError,
    connect_repository,
)


def run(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked repository coroutine unexpectedly suspended")


def public_repo():
    return {
        "id": 4815162342,
        "html_url": "https://github.com/owner/repo",
        "full_name": "owner/repo",
        "name": "repo",
        "owner": {"login": "owner"},
        "description": "Example repository",
        "private": False,
        "default_branch": "main",
        "language": "Python",
        "stargazers_count": 5,
        "forks_count": 2,
        "open_issues_count": 1,
        "created_at": "2024-01-01T00:00:00Z",
        "updated_at": "2025-01-01T00:00:00Z",
    }


class FakeRepositoryCollection:
    def __init__(self, existing_identity=None, insert_error=None):
        self.existing_identity = existing_identity
        self.insert_error = insert_error
        self.find_queries = []
        self.inserted = []

    async def find_one(self, query, projection=None):
        self.find_queries.append((query, projection))
        return self.existing_identity

    async def insert_one(self, document):
        if self.insert_error:
            raise self.insert_error
        self.inserted.append(document.copy())
        return SimpleNamespace(inserted_id=ObjectId())


class FakeGithubClient:
    def __init__(self, response=None, error=None, **kwargs):
        self.response = response
        self.error = error

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def get(self, _url, headers=None):
        if self.error:
            raise self.error
        return self.response


class RepositoryConnectionTests(unittest.TestCase):
    def test_valid_public_repository_saves_compatible_metadata(self):
        collection = FakeRepositoryCollection()
        db = SimpleNamespace(repositories=collection)
        with patch("app.services.repository_service.fetch_github_repository", new=AsyncMock(return_value=public_repo())):
            result = run(connect_repository(db, "https://github.com/owner/repo"))

        self.assertEqual(result["full_name"], "owner/repo")
        self.assertEqual(result["github_repo_id"], 4815162342)
        self.assertEqual(result["visibility"], "public")
        self.assertEqual(result["default_branch"], "main")
        self.assertEqual(result["connection_status"], "connected")
        self.assertEqual(collection.inserted[0]["user_id"], "dev-user")

    def test_invalid_and_non_github_urls_are_rejected_before_network(self):
        db = SimpleNamespace(repositories=FakeRepositoryCollection())
        for url in (
            "not-a-url",
            "http://github.com/owner/repo",
            "https://example.com/owner/repo",
            "https://github.com/owner/repo/tree/main",
            "https://user@github.com/owner/repo",
        ):
            with self.subTest(url=url), self.assertRaises(RepositoryConnectionError) as raised:
                run(connect_repository(db, url))
            self.assertEqual(raised.exception.status_code, 400)

    def test_invalid_url_is_http_400_at_repository_endpoint(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=SimpleNamespace(repositories=FakeRepositoryCollection()))))
        for url in ("not-a-url", "https://example.com/owner/repo"):
            with self.subTest(url=url), self.assertRaises(HTTPException) as raised:
                run(add_repository(SimpleNamespace(repo_url=url), request))
            self.assertEqual(raised.exception.status_code, 400)

    def test_duplicate_github_identity_for_same_user_returns_conflict(self):
        collection = FakeRepositoryCollection(existing_identity={"_id": ObjectId()})
        db = SimpleNamespace(repositories=collection)
        with patch("app.services.repository_service.fetch_github_repository", new=AsyncMock(return_value=public_repo())):
            with self.assertRaises(RepositoryConnectionError) as raised:
                run(connect_repository(db, "https://github.com/new-owner/new-name"))
        self.assertEqual(raised.exception.status_code, 409)
        self.assertEqual(collection.find_queries[0][0], {"user_id": "dev-user", "github_repo_id": 4815162342})
        self.assertEqual(collection.inserted, [])

    def test_same_github_identity_is_scoped_to_application_user(self):
        collection = FakeRepositoryCollection()
        db = SimpleNamespace(repositories=collection)
        with (
            patch("app.services.repository_service.DEV_USER_ID", "other-user"),
            patch("app.services.repository_service.fetch_github_repository", new=AsyncMock(return_value=public_repo())),
        ):
            result = run(connect_repository(db, "https://github.com/owner/repo"))
        self.assertEqual(result["github_repo_id"], 4815162342)
        self.assertEqual(collection.find_queries[0][0]["user_id"], "other-user")

    def test_duplicate_url_index_conflict_remains_handled(self):
        collection = FakeRepositoryCollection(insert_error=DuplicateKeyError("duplicate key"))
        with patch("app.services.repository_service.fetch_github_repository", new=AsyncMock(return_value=public_repo())):
            with self.assertRaises(RepositoryConnectionError) as raised:
                run(connect_repository(SimpleNamespace(repositories=collection), "https://github.com/owner/repo"))
        self.assertEqual(raised.exception.status_code, 409)

    def test_private_repository_is_not_imported_using_global_credentials(self):
        private_repo = {**public_repo(), "private": True}
        with patch("app.services.repository_service.fetch_github_repository", new=AsyncMock(return_value=private_repo)):
            with self.assertRaises(RepositoryConnectionError) as raised:
                run(connect_repository(SimpleNamespace(repositories=FakeRepositoryCollection()), "https://github.com/owner/repo"))
        self.assertEqual(raised.exception.status_code, 403)

    def test_github_statuses_are_safely_classified(self):
        cases = ((401, 401), (403, 403), (404, 404), (429, 429), (503, 502))
        for github_status, expected_status in cases:
            response = httpx.Response(github_status, json={"message": "upstream detail must stay hidden"})
            with self.subTest(github_status=github_status), patch(
                "app.ingestion.github_connector.httpx.AsyncClient",
                return_value=FakeGithubClient(response=response),
            ):
                with self.assertRaises(GitHubRepositoryError) as raised:
                    run(fetch_github_repository("owner", "repo"))
            self.assertEqual(raised.exception.status_code, expected_status)
            self.assertNotIn("upstream detail", str(raised.exception))

    def test_github_403_rate_limit_is_classified_as_429(self):
        response = httpx.Response(403, headers={"X-RateLimit-Remaining": "0"}, json={"message": "rate limited"})
        with patch("app.ingestion.github_connector.httpx.AsyncClient", return_value=FakeGithubClient(response=response)):
            with self.assertRaises(GitHubRepositoryError) as raised:
                run(fetch_github_repository("owner", "repo"))
        self.assertEqual(raised.exception.status_code, 429)

    def test_network_timeout_is_mapped_to_gateway_timeout(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object())))
        with patch("app.api.v1.endpoints.repositories.connect_repository", new=AsyncMock(side_effect=httpx.TimeoutException("secret details"))):
            with self.assertRaises(HTTPException) as raised:
                run(add_repository(SimpleNamespace(repo_url="https://github.com/owner/repo"), request))
        self.assertEqual(raised.exception.status_code, 504)
        self.assertEqual(raised.exception.detail, "GitHub API request timed out")

    def test_github_error_status_is_preserved_by_connection_endpoint(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object())))
        for status in (401, 403, 404, 429, 502):
            with self.subTest(status=status), patch(
                "app.api.v1.endpoints.repositories.connect_repository",
                new=AsyncMock(side_effect=GitHubRepositoryError(status, "safe GitHub error")),
            ):
                with self.assertRaises(HTTPException) as raised:
                    run(add_repository(SimpleNamespace(repo_url="https://github.com/owner/repo"), request))
            self.assertEqual(raised.exception.status_code, status)
            self.assertEqual(raised.exception.detail, "safe GitHub error")

    def test_connection_endpoint_preserves_metadata_response_shape(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(db=object())))
        with patch("app.api.v1.endpoints.repositories.connect_repository", new=AsyncMock(return_value={
            "id": str(ObjectId()),
            "name": "repo",
            "owner_login": "owner",
            "full_name": "owner/repo",
            "github_repo_id": 4815162342,
            "visibility": "public",
            "private": False,
            "default_branch": "main",
            "description": "Example repository",
            "repo_url": "https://github.com/owner/repo",
            "connection_status": "connected",
        })):
            result = run(add_repository(SimpleNamespace(repo_url="https://github.com/owner/repo"), request))
        self.assertEqual(result["message"], "Repository connected successfully")
        self.assertEqual(result["repository"]["full_name"], "owner/repo")
        self.assertEqual(result["repository"]["visibility"], "public")
        self.assertEqual(result["repository"]["connection_status"], "connected")


if __name__ == "__main__":
    unittest.main()
