from fastapi import APIRouter, HTTPException, Request
from pymongo.errors import PyMongoError
from pymilvus.exceptions import MilvusException

from app.schemas.retrieval import RetrievalRequest, RetrievalResponse
from app.retrieval.errors import RetrievalServiceError
from app.services.retrieval_service import retrieve_repository_chunks

router = APIRouter()


@router.post("/repositories/{repository_id}/search", response_model=RetrievalResponse)
async def search_repository(
    repository_id: str,
    data: RetrievalRequest,
    request: Request,
):
    try:
        return await retrieve_repository_chunks(
            request.app.state.db,
            getattr(request.app.state, "milvus_client", None),
            repository_id,
            data.query,
            data.top_k,
            data.commit_id,
        )
    except RetrievalServiceError as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(status_code=503, detail="Retrieval could not access MongoDB") from error
    except MilvusException as error:
        raise HTTPException(status_code=502, detail="Milvus search request failed") from error
