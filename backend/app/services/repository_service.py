
from datetime import datetime, timezone
from urllib.parse import urlsplit

from pymongo.errors import DuplicateKeyError

from app.ingestion.github_connector import fetch_github_repository


# Temporary ID until authentication is implemented
DEV_USER_ID = "dev-user"


async def connect_repository(db, repo_url: str):

    # Validate and extract GitHub owner and repository name
    parsed_url = urlsplit(str(repo_url))

    if parsed_url.scheme != "https":
        raise ValueError("Only HTTPS GitHub URLs are allowed")

    if parsed_url.hostname not in {
        "github.com",
        "www.github.com"
    }:
        raise ValueError("Only GitHub URLs are allowed")

    parts = parsed_url.path.strip("/").split("/")

    if len(parts) != 2:
        raise ValueError("Invalid GitHub repository URL")

    owner, repo = parts

    if repo.endswith(".git"):
        repo = repo[:-4]

    if not owner or not repo:
        raise ValueError("Invalid GitHub repository URL")

    # Fetch repository details from GitHub
    github_data = await fetch_github_repository(owner, repo)

    # Prepare repository metadata
    repository_data = {
        "user_id": DEV_USER_ID,
        "github_repo_id": github_data["id"],
        "repo_url": github_data["html_url"],
        "full_name": github_data["full_name"],
        "name": github_data["name"],
        "owner_login": github_data["owner"]["login"],
        "description": github_data.get("description"),
        "private": github_data["private"],
        "default_branch": github_data["default_branch"],
        "language": github_data.get("language"),
        "stargazers_count": github_data["stargazers_count"],
        "forks_count": github_data["forks_count"],
        "open_issues_count": github_data["open_issues_count"],
        "github_created_at": github_data["created_at"],
        "github_updated_at": github_data["updated_at"],
        "connected_at": datetime.now(timezone.utc)
    }

    # Save repository in MongoDB
    try:
        result = await db.repositories.insert_one(repository_data)

    except DuplicateKeyError:
        raise ValueError("This repository is already connected")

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
        repository["id"] = str(repository.pop("_id"))
        repository.pop("user_id", None)
        repositories.append(repository)

    return repositories
