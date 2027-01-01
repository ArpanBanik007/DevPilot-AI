"""Fetch filtered text files from a public GitHub repository without persistence."""

import base64
import binascii
import asyncio
from dataclasses import dataclass
import os
import time
from pathlib import PurePosixPath
from typing import AsyncIterator
from urllib.parse import quote

import httpx

from app.ingestion.file_filter import (
    ALLOWED_EXTENSIONS,
    contains_sensitive_content,
    file_exclusion_reason,
    get_max_file_size_bytes,
    is_binary_content,
)


GITHUB_API = "https://api.github.com"
REQUEST_TIMEOUT_SECONDS = 20.0
_REQUEST_PACE_LOCK = asyncio.Lock()
_NEXT_REQUEST_AT = 0.0


class GitHubIngestionError(Exception):
    def __init__(self, status_code: int, message: str, retry_after: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass
class RepositoryFileStats:
    commit_id: str | None = None
    total_files_found: int = 0
    files_included: int = 0
    files_excluded: int = 0
    failed_files: int = 0
    supported_files: int = 0
    files_accepted: int = 0
    files_downloaded: int = 0
    excluded_by_reason: dict[str, int] | None = None

    def record_exclusion(self, reason: str) -> None:
        self.files_excluded += 1
        if self.excluded_by_reason is None:
            self.excluded_by_reason = {}
        self.excluded_by_reason[reason] = self.excluded_by_reason.get(reason, 0) + 1


@dataclass(frozen=True)
class RepositorySnapshot:
    commit_id: str
    tree_sha: str


def _request_interval_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("GITHUB_API_MIN_INTERVAL_SECONDS", "1.0")))
    except ValueError:
        return 1.0


async def _pace_github_request() -> None:
    """Serialize GitHub requests and spread them out to avoid request bursts."""
    global _NEXT_REQUEST_AT
    async with _REQUEST_PACE_LOCK:
        now = time.monotonic()
        wait_seconds = max(0.0, _NEXT_REQUEST_AT - now)
        if wait_seconds:
            await asyncio.sleep(wait_seconds)
        _NEXT_REQUEST_AT = time.monotonic() + _request_interval_seconds()


def _rate_limit_retry_after(response: httpx.Response) -> int | None:
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(1, int(float(retry_after)))
        except ValueError:
            pass
    if response.headers.get("X-RateLimit-Remaining") == "0":
        try:
            return max(1, int(response.headers["X-RateLimit-Reset"]) - int(time.time()))
        except (KeyError, ValueError):
            pass
    return None


def _github_headers() -> dict[str, str]:
    # This loader is exclusively for public, user-triggered ingestion. Never
    # attach a shared backend token: stale visibility metadata must not turn a
    # public import into access to a private repository.
    return {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


async def _get_json(client: httpx.AsyncClient, url: str, params: dict | None = None) -> dict:
    await _pace_github_request()
    response = await client.get(url, params=params)
    if response.status_code == 404:
        raise GitHubIngestionError(404, "Repository or file was not found on GitHub")
    if response.status_code == 409:
        raise GitHubIngestionError(409, "The GitHub repository is empty or cannot be read")
    if response.status_code in (403, 429):
        try:
            error_payload = response.json() if response.content else {}
        except (ValueError, TypeError):
            error_payload = {}
        message = " ".join(str(error_payload.get("message", "")).lower().split()) if isinstance(error_payload, dict) else ""
        retry_after = _rate_limit_retry_after(response)
        is_rate_limited = (
            response.status_code == 429
            or retry_after is not None
            or "rate limit" in message
            or "secondary rate" in message
        )
        if is_rate_limited:
            retry_after = retry_after or 60
            raise GitHubIngestionError(
                429,
                f"GitHub rate limit reached. Try again in about {retry_after} seconds.",
                retry_after=retry_after,
            )
        raise GitHubIngestionError(403, "GitHub denied access to this public repository")
    if response.is_error:
        raise GitHubIngestionError(502, "GitHub API could not load repository files")
    try:
        payload = response.json()
    except (ValueError, TypeError) as error:
        raise GitHubIngestionError(502, "GitHub returned an invalid JSON response") from error
    if not isinstance(payload, dict):
        raise GitHubIngestionError(502, "GitHub returned an unexpected response")
    return payload


async def _resolve_snapshot(
    client: httpx.AsyncClient,
    owner: str,
    repository: str,
    default_branch: str,
) -> RepositorySnapshot:
    repo_path = f"repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
    commit = await _get_json(
        client,
        f"{GITHUB_API}/{repo_path}/commits/{quote(default_branch, safe='')}",
    )
    commit_id = commit.get("sha")
    tree_sha = commit.get("commit", {}).get("tree", {}).get("sha")
    if not isinstance(commit_id, str) or not commit_id or not isinstance(tree_sha, str) or not tree_sha:
        raise GitHubIngestionError(502, "GitHub returned incomplete commit metadata")
    return RepositorySnapshot(commit_id=commit_id, tree_sha=tree_sha)


async def resolve_repository_snapshot(
    owner: str,
    repository: str,
    default_branch: str,
) -> RepositorySnapshot:
    """Resolve one immutable commit/tree pair before ingestion starts."""
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, headers=_github_headers()) as client:
        return await _resolve_snapshot(client, owner, repository, default_branch)


async def _tree_blobs(
    client: httpx.AsyncClient,
    owner: str,
    repository: str,
    tree_sha: str,
) -> AsyncIterator[dict]:
    repo_path = f"repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
    initial = await _get_json(
        client,
        f"{GITHUB_API}/{repo_path}/git/trees/{quote(tree_sha, safe='')}",
        params={"recursive": "1"},
    )

    if not initial.get("truncated", False):
        for entry in initial.get("tree", []):
            if entry.get("type") == "blob":
                yield entry
        return

    # The recursive endpoint truncates very large trees. Walk each directory
    # separately so the API's per-tree response stays bounded.
    root_sha = initial.get("sha")
    if not root_sha:
        raise GitHubIngestionError(502, "GitHub returned a truncated tree without a tree ID")
    pending_trees = [(root_sha, "")]
    visited_trees: set[tuple[str, str]] = set()

    while pending_trees:
        tree_sha, prefix = pending_trees.pop()
        if (tree_sha, prefix) in visited_trees:
            continue
        visited_trees.add((tree_sha, prefix))
        tree_data = await _get_json(client, f"{GITHUB_API}/{repo_path}/git/trees/{tree_sha}")
        for entry in tree_data.get("tree", []):
            entry_path = f"{prefix}/{entry.get('path', '')}".strip("/") if prefix else entry.get("path", "")
            if entry.get("type") == "blob":
                yield {**entry, "path": entry_path}
            elif entry.get("type") == "tree" and entry.get("sha"):
                pending_trees.append((entry["sha"], entry_path))


async def _iterate_repository_files(
    client: httpx.AsyncClient,
    owner: str,
    repository: str,
    default_branch: str,
    stats: RepositoryFileStats,
    max_file_size: int | None = None,
    snapshot: RepositorySnapshot | None = None,
) -> AsyncIterator[dict[str, str | int]]:
    snapshot = snapshot or await _resolve_snapshot(client, owner, repository, default_branch)
    stats.commit_id = snapshot.commit_id
    file_size_limit = max_file_size if max_file_size is not None else get_max_file_size_bytes()
    async for entry in _tree_blobs(client, owner, repository, snapshot.tree_sha):
        path = entry.get("path", "")
        size = entry.get("size", 0)
        stats.total_files_found += 1

        if isinstance(path, str) and isinstance(size, int):
            # Keep the extension count distinct from the final path/size decision.
            if PurePosixPath(path).suffix.lower() in ALLOWED_EXTENSIONS:
                stats.supported_files += 1
            reason = file_exclusion_reason(path, size, file_size_limit)
        else:
            reason = "invalid_tree_entry"
        # Apply path and declared-size filters before downloading file data.
        if reason is not None:
            stats.record_exclusion(reason)
            continue
        stats.files_accepted += 1

        blob_sha = entry.get("sha")
        if not blob_sha:
            stats.record_exclusion("missing_blob_sha")
            continue

        repo_path = f"repos/{quote(owner, safe='')}/{quote(repository, safe='')}"
        try:
            blob = await _get_json(client, f"{GITHUB_API}/{repo_path}/git/blobs/{quote(blob_sha, safe='')}")
        except GitHubIngestionError as error:
            if error.status_code == 404:
                stats.failed_files += 1
                if stats.excluded_by_reason is None:
                    stats.excluded_by_reason = {}
                stats.excluded_by_reason["github_blob_not_found"] = stats.excluded_by_reason.get("github_blob_not_found", 0) + 1
                continue
            raise
        try:
            encoded_content = blob.get("content", "")
            if blob.get("encoding") != "base64" or not isinstance(encoded_content, str):
                raise ValueError("Unsupported GitHub blob encoding")
            raw_content = base64.b64decode("".join(encoded_content.split()), validate=True)
        except (binascii.Error, ValueError, TypeError):
            stats.record_exclusion("invalid_blob_encoding")
            continue

        stats.files_downloaded += 1
        if len(raw_content) > file_size_limit:
            stats.record_exclusion("file_size_limit_after_download")
            continue
        if is_binary_content(raw_content):
            stats.record_exclusion("binary_content")
            continue

        try:
            content = raw_content.decode("utf-8")
        except UnicodeDecodeError:
            stats.record_exclusion("invalid_utf8")
            continue
        if contains_sensitive_content(content):
            stats.record_exclusion("sensitive_content")
            continue

        stats.files_included += 1
        yield {
            "path": path,
            "content": content,
            "size": len(raw_content),
            "extension": "." + path.rsplit(".", 1)[-1].lower() if "." in path else "",
        }


async def iter_repository_files(
    owner: str,
    repository: str,
    default_branch: str,
    stats: RepositoryFileStats | None = None,
    max_file_size: int | None = None,
    snapshot: RepositorySnapshot | None = None,
) -> AsyncIterator[dict[str, str | int]]:
    """Yield one safe source/document file at a time; no contents are stored."""
    file_stats = stats if stats is not None else RepositoryFileStats()
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, headers=_github_headers()) as client:
        async for repository_file in _iterate_repository_files(
            client, owner, repository, default_branch, file_stats, max_file_size, snapshot
        ):
            yield repository_file
