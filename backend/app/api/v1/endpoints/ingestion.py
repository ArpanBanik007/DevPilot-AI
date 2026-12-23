import httpx
from fastapi import APIRouter, HTTPException, Request
from pymongo.errors import PyMongoError

from app.ingestion.repository_loader import GitHubIngestionError
from app.services.ingestion_service import IngestionServiceError, ingest_repository

router = APIRouter()


@router.post("/repositories/{repository_id}/ingest")
async def start_repository_ingestion(repository_id: str, request: Request):
    try:
        return await ingest_repository(request.app.state.db, repository_id)
    except (IngestionServiceError, GitHubIngestionError) as error:
        headers = None
        if isinstance(error, GitHubIngestionError) and error.retry_after:
            headers = {"Retry-After": str(error.retry_after)}
        raise HTTPException(
            status_code=error.status_code,
            detail=str(error),
            headers=headers,
        ) from error
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail="Could not communicate with GitHub while loading repository files",
        ) from error
    except PyMongoError as error:
        raise HTTPException(status_code=503, detail="Repository ingestion could not access the database") from error
