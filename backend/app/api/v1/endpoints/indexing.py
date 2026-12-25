from fastapi import APIRouter, HTTPException, Request
from pymongo.errors import PyMongoError
from pymilvus.exceptions import MilvusException

from app.db.milvus import MilvusConfigurationError
from app.indexing.vector_indexer import IndexingError, index_repository_chunks
from app.schemas.indexing import IndexingRequest, IndexingResponse

router = APIRouter()


@router.post("/repositories/{repository_id}/index", response_model=IndexingResponse)
async def index_repository(
    repository_id: str,
    request: Request,
    data: IndexingRequest | None = None,
):
    try:
        result = await index_repository_chunks(
            request.app.state.db,
            getattr(request.app.state, "milvus_client", None),
            repository_id,
            data.commit_id if data else None,
        )

        return result
    except (IndexingError, MilvusConfigurationError) as error:
        status_code = error.status_code if isinstance(error, IndexingError) else 503
        raise HTTPException(status_code=status_code, detail=str(error)) from error
    except PyMongoError as error:
        raise HTTPException(status_code=503, detail="Indexing could not access MongoDB") from error
    except MilvusException as error:
        raise HTTPException(status_code=502, detail="Milvus indexing request failed") from error
