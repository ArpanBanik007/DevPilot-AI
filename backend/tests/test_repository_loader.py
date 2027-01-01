import base64
import os
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from app.ingestion.repository_loader import (
    GitHubIngestionError,
    RepositoryFileStats,
    _get_json,
    _iterate_repository_files,
)


class FakeResponse:
    def __init__(self, payload: dict, status_code: int = 200, headers: dict | None = None):
        self.payload = payload
        self.status_code = status_code
        self.is_error = status_code >= 400
        self.headers = headers or {}
        self.content = b"{}" if payload else b""

    def json(self) -> dict:
        return self.payload


class FakeClient:
    def __init__(self, handler):
        self.handler = handler

    async def get(self, url: str, params: dict | None = None):
        return self.handler(urlsplit(url).path, params)


def collect_async_iterator(async_iterator):
    """Drain async generators backed by fake I/O that completes immediately."""
    collected = []
    while True:
        next_item = async_iterator.__anext__()
        try:
            item = next_item.send(None)
        except StopIteration as completed:
            collected.append(completed.value)
        except StopAsyncIteration:
            return collected
        else:
            collected.append(item)


class RepositoryLoaderTests(unittest.TestCase):
    def setUp(self):
        self.pace_patcher = patch("app.ingestion.repository_loader._request_interval_seconds", return_value=0)
        self.pace_patcher.start()
        self.addCleanup(self.pace_patcher.stop)

    def test_maps_github_not_found_conflict_and_rate_limit_responses(self):
        for upstream_status, expected_status in ((404, 404), (409, 409), (403, 403), (429, 429)):
            with self.subTest(upstream_status=upstream_status):
                client = FakeClient(lambda path, params: FakeResponse({}, upstream_status))
                request = _get_json(client, "https://api.github.com/repos/owner/repo")
                with self.assertRaises(GitHubIngestionError) as raised:
                    request.send(None)
                self.assertEqual(raised.exception.status_code, expected_status)

    def test_global_github_token_is_not_used_for_public_repository_requests(self):
        with patch.dict(os.environ, {"GITHUB_TOKEN": "test-token"}), \
             patch("app.config.settings.GITHUB_TOKEN", "test-token"):
            from app.ingestion.repository_loader import _github_headers
            headers = _github_headers()
            self.assertNotIn("Authorization", headers)
            self.assertEqual(headers["Accept"], "application/vnd.github+json")

    def test_rate_limit_error_preserves_retry_after_and_distinguishes_permissions(self):
        limited = FakeClient(lambda path, params: FakeResponse(
            {"message": "API rate limit exceeded"},
            status_code=403,
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1900000000"},
        ))
        with self.assertRaises(GitHubIngestionError) as raised:
            _get_json(limited, "https://api.github.com/repos/owner/repo").send(None)
        self.assertEqual(raised.exception.status_code, 429)
        self.assertIsNotNone(raised.exception.retry_after)

        denied = FakeClient(lambda path, params: FakeResponse(
            {"message": "Resource not accessible"}, status_code=403
        ))
        with self.assertRaises(GitHubIngestionError) as raised:
            _get_json(denied, "https://api.github.com/repos/owner/repo").send(None)
        self.assertEqual(raised.exception.status_code, 403)

    def test_falls_back_when_recursive_tree_is_truncated_and_filters_files(self):
        contents = {
            "sha-readme": b"# Project\n",
            "sha-main": b"print('safe')\n",
            "sha-env": b"API_KEY=super-secret-value-12345\n",
        }

        def handler(path: str, params: dict | None = None) -> FakeResponse:
            if path.endswith("/commits/main"):
                return FakeResponse({"sha": "commit-123", "commit": {"tree": {"sha": "sha-root"}}})
            if path.endswith("/git/trees/sha-root") and params == {"recursive": "1"}:
                return FakeResponse({"sha": "sha-root", "truncated": True, "tree": []})
            if path.endswith("/git/trees/sha-root"):
                return FakeResponse({"tree": [
                    {"path": "src", "type": "tree", "sha": "sha-src"},
                    {"path": "README.md", "type": "blob", "sha": "sha-readme", "size": len(contents["sha-readme"])},
                    {"path": ".env", "type": "blob", "sha": "sha-env", "size": len(contents["sha-env"])},
                ]})
            if path.endswith("/git/trees/sha-src"):
                return FakeResponse({"tree": [
                    {"path": "main.py", "type": "blob", "sha": "sha-main", "size": len(contents["sha-main"])},
                    {"path": "node_modules", "type": "tree", "sha": "sha-node"},
                ]})
            if path.endswith("/git/trees/sha-node"):
                return FakeResponse({"tree": [
                    {"path": "dep.js", "type": "blob", "sha": "sha-dep", "size": 20},
                ]})
            blob_sha = path.rsplit("/", 1)[-1]
            body = contents.get(blob_sha, b"ignored")
            return FakeResponse({
                "encoding": "base64",
                "content": base64.b64encode(body).decode(),
            })

        stats = RepositoryFileStats()
        client = FakeClient(handler)
        files = collect_async_iterator(_iterate_repository_files(
            client, "owner", "repo", "main", stats, max_file_size=1000
        ))

        self.assertEqual({file["path"] for file in files}, {"README.md", "src/main.py"})
        self.assertEqual(stats.total_files_found, 4)
        self.assertEqual(stats.files_included, 2)
        self.assertEqual(stats.files_excluded, 2)
        self.assertEqual(stats.supported_files, 3)
        self.assertEqual(stats.files_accepted, 2)
        self.assertEqual(stats.files_downloaded, 2)
        self.assertEqual(stats.excluded_by_reason, {
            "sensitive_or_dependency_filename": 1,
            "excluded_directory": 1,
        })
        self.assertEqual(stats.commit_id, "commit-123")
        self.assertTrue(all("content" in file for file in files))

    def test_declared_oversize_file_is_filtered_before_blob_request(self):
        blob_requests = []

        def handler(path: str, params: dict | None = None) -> FakeResponse:
            if path.endswith("/commits/main"):
                return FakeResponse({"sha": "commit-456", "commit": {"tree": {"sha": "tree-456"}}})
            if path.endswith("/git/trees/tree-456"):
                return FakeResponse({"truncated": False, "tree": [
                    {"path": "large.py", "type": "blob", "sha": "sha-large", "size": 1001},
                ]})
            blob_requests.append(path)
            return FakeResponse({}, status_code=500)

        stats = RepositoryFileStats()
        client = FakeClient(handler)
        files = collect_async_iterator(_iterate_repository_files(
            client, "owner", "repo", "main", stats, max_file_size=1000
        ))

        self.assertEqual(files, [])
        self.assertEqual(stats.files_excluded, 1)
        self.assertEqual(stats.excluded_by_reason, {"file_size_limit": 1})
        self.assertEqual(blob_requests, [])
        self.assertEqual(stats.commit_id, "commit-456")


if __name__ == "__main__":
    unittest.main()
