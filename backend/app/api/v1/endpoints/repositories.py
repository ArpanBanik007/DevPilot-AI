
import httpx
from fastapi import APIRouter, Request, HTTPException
from fastapi.encoders import jsonable_encoder
from pymongo.errors import PyMongoError

from app.ingestion.github_connector import GitHubRepositoryError
from app.schemas.repository import RepositoryCreate
from app.services.repository_service import (
    RepositoryConnectionError,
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

    except RepositoryConnectionError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=str(error),
        ) from error
    except GitHubRepositoryError as error:
        raise HTTPException(
            status_code=error.status_code,
            detail=str(error),
        ) from error
    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=504,
            detail="GitHub API request timed out",
        ) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with GitHub API"
        ) from error
    except PyMongoError as error:
        raise HTTPException(
            status_code=503,
            detail="Could not save the repository to the database"
        ) from error
