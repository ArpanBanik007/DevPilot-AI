
from datetime import datetime, timezone
import re
from urllib.parse import urlsplit

from pymongo.errors import DuplicateKeyError

from app.ingestion.github_connector import fetch_github_repository


# Temporary ID until authentication is implemented
DEV_USER_ID = "dev-user"


class RepositoryConnectionError(ValueError):
    """A safe repository connection error with its intended HTTP status."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code


async def connect_repository(db, repo_url: str):
    try:
        parsed_url = urlsplit(str(repo_url))
        port = parsed_url.port
    except (TypeError, ValueError):
        raise RepositoryConnectionError(400, "Invalid GitHub repository URL") from None

    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname not in {"github.com", "www.github.com"}
        or parsed_url.username is not None
        or parsed_url.password is not None
        or port is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise RepositoryConnectionError(400, "Use an HTTPS GitHub repository URL")

    parts = parsed_url.path.strip("/").split("/")
    if len(parts) != 2:
        raise RepositoryConnectionError(400, "GitHub URL must contain an owner and repository name")

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]
    if (
        not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?", owner)
        or not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", repo)
        or repo in {".", ".."}
    ):
        raise RepositoryConnectionError(400, "Invalid GitHub owner or repository name")

    # Fetch repository details from GitHub
    github_data = await fetch_github_repository(owner, repo)
    if github_data.get("private") is True:
        # A global backend token is not a user's authorization to import private code.
        raise RepositoryConnectionError(403, "Private repositories require an authorized GitHub account connection")

    github_repo_id = github_data.get("id")
    if github_repo_id is None:
        raise RepositoryConnectionError(502, "GitHub returned incomplete repository metadata")

    existing_identity = await db.repositories.find_one(
        {"user_id": DEV_USER_ID, "github_repo_id": github_repo_id},
        {"_id": 1},
    )
    if existing_identity is not None:
        raise RepositoryConnectionError(409, "This repository is already connected")

    # The existing unique (user_id, repo_url) index remains the atomic race guard
    # for canonical URLs. A github_repo_id unique index would require a separate
    # duplicate-data check/migration, so this phase does not change DB indexes.

    # Prepare repository metadata
    repository_data = {
        "user_id": DEV_USER_ID,
        "github_repo_id": github_repo_id,
        "repo_url": github_data["html_url"],
        "full_name": github_data["full_name"],
        "name": github_data["name"],
        "owner_login": github_data["owner"]["login"],
        "description": github_data.get("description"),
        "private": github_data["private"],
        "visibility": "private" if github_data["private"] else "public",
        "default_branch": github_data["default_branch"],
        "language": github_data.get("language"),
        "stargazers_count": github_data["stargazers_count"],
        "forks_count": github_data["forks_count"],
        "open_issues_count": github_data["open_issues_count"],
        "github_created_at": github_data["created_at"],
        "github_updated_at": github_data["updated_at"],
        "connected_at": datetime.now(timezone.utc),
        "connection_status": "connected",
    }

    # Save repository in MongoDB
    try:
        result = await db.repositories.insert_one(repository_data)

    except DuplicateKeyError:
        raise RepositoryConnectionError(409, "This repository is already connected") from None

    # Convert MongoDB ObjectId into string
    repository_data["id"] = str(result.inserted_id)

    # Remove raw ObjectId from API response data
    repository_data.pop("_id", None)

    return repository_data


async def get_connected_repositories(db):
    """Return connected repositories for the temporary development user."""
    cursor = db.repositories.find(
        {"user_id": DEV_USER_ID},
        {"user_id": 0}
    ).sort("connected_at", -1)

    repositories = []
    async for repository in cursor:
        object_id = repository.pop("_id")
        repository["id"] = str(object_id)
        repository.pop("user_id", None)
        if "visibility" not in repository:
            private_value = repository.get("private")
            repository["visibility"] = (
                "private" if private_value is True
                else "public" if private_value is False
                else "unknown"
            )
        repository.setdefault("connection_status", "connected")
        latest_job = await db.indexing_jobs.find_one(
            {"repository_id": object_id},
            sort=[("started_at", -1)],
            projection={"commit_id": 1, "status": 1},
        )
        repository["indexed_commit_id"] = None
        repository["indexing_status"] = "not_indexed"
        if latest_job:
            repository["indexed_commit_id"] = latest_job.get("commit_id")
            job_status = latest_job.get("status")
            if job_status != "completed":
                repository["indexing_status"] = {
                    "processing": "ingesting",
                    "failed": "ingestion_failed",
                }.get(job_status, "not_indexed")
            elif latest_job.get("commit_id"):
                chunk_cursor = await db.repository_chunks.aggregate([
                    {
                        "$match": {
                            "repo_id": repository["id"],
                            "commit_id": latest_job["commit_id"],
                        }
                    },
                    {"$group": {"_id": "$indexing_status", "count": {"$sum": 1}}},
                ])
                counts = {}
                async for row in chunk_cursor:
                    counts[row.get("_id") or "pending"] = row.get("count", 0)
                total = sum(counts.values())
                indexed = counts.get("indexed", 0)
                if total == 0:
                    status = "no_chunks"
                elif indexed == total:
                    status = "indexed"
                elif counts.get("indexing", 0):
                    status = "indexing"
                elif counts.get("failed", 0) and indexed:
                    status = "partially_indexed"
                elif counts.get("failed", 0):
                    status = "failed"
                else:
                    status = "pending"
                repository["indexing_status"] = status
        repositories.append(repository)

    return repositories
