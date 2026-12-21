
import httpx
from bson import ObjectId
from fastapi import APIRouter, Request, HTTPException
from fastapi.encoders import jsonable_encoder
from pymongo.errors import PyMongoError

from app.ingestion.repository_loader import (
    GitHubIngestionError,
    RepositoryFileStats,
    iter_repository_files,
)
from app.schemas.repository import RepositoryCreate
from app.services.repository_service import (
    DEV_USER_ID,
    connect_repository,
    get_connected_repositories,
)


router = APIRouter()


@router.get("/repositories")
async def get_repositories(request: Request):
    try:
        repositories = await get_connected_repositories(request.app.state.db)
        return jsonable_encoder(repositories)
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not load connected repositories from the database"
        ) from error


@router.post("/repositories/{repository_id}/ingest")
async def ingest_repository(repository_id: str, request: Request):
    if not ObjectId.is_valid(repository_id):
        raise HTTPException(status_code=400, detail="Invalid repository ID")

    try:
        repository = await request.app.state.db.repositories.find_one({
            "_id": ObjectId(repository_id),
            "user_id": DEV_USER_ID,
        })
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not load the repository from the database"
        ) from error

    if repository is None:
        raise HTTPException(status_code=404, detail="Repository not found")
    if repository.get("private"):
        raise HTTPException(status_code=403, detail="Only public repositories can be ingested")

    owner = repository.get("owner_login")
    name = repository.get("name")
    default_branch = repository.get("default_branch")
    if not all(isinstance(value, str) and value for value in (owner, name, default_branch)):
        raise HTTPException(status_code=422, detail="Repository metadata is incomplete")

    stats = RepositoryFileStats()
    try:
        async for _ in iter_repository_files(owner, name, default_branch, stats):
            # The loader yields one filtered file at a time. Contents are not
            # persisted or included in this response; later phases can consume
            # each item directly into a chunking pipeline.
            pass
    except GitHubIngestionError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with GitHub while loading repository files"
        ) from error

    return {
        "message": "Repository ingestion completed",
        "repository_id": repository_id,
        "total_files_found": stats.total_files_found,
        "files_included": stats.files_included,
        "files_excluded": stats.files_excluded,
        "status": "completed",
    }


@router.post("/repositories", status_code=201)
async def add_repository(
    data: RepositoryCreate,
    request: Request
):

    db = request.app.state.db

    try:

        repository = await connect_repository(
            db,
            str(data.repo_url)
        )

        # Convert non-JSON Python values before response
        repository = jsonable_encoder(repository)

        return {
            "message": "Repository connected successfully",
            "repository": repository
        }

    except ValueError as error:

        message = str(error)

        status_code = 409 if "already connected" in message else 400

        raise HTTPException(
            status_code=status_code,
            detail=message
        )

    except httpx.HTTPError:

        raise HTTPException(
            status_code=502,
            detail="Could not communicate with GitHub API"
        )
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not save the repository to the database"
        ) from error
