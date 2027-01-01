
from fastapi import APIRouter

from app.api.v1.endpoints import (
    auth,
    health,
    db_health,
    repositories,
    ingestion,
    indexing,
    retrieval,
    chat,
)


api_router = APIRouter()

api_router.include_router(auth.router, tags=["Authentication"])

api_router.include_router(
    health.router,
    tags=["Health"]
)

api_router.include_router(
    db_health.router,
    tags=["Database"]
)

api_router.include_router(
    repositories.router,
    tags=["Repositories"]
)

api_router.include_router(
    ingestion.router,
    tags=["Repository Ingestion"]
)

api_router.include_router(indexing.router, tags=["Repository Indexing"])
api_router.include_router(retrieval.router, tags=["Repository Retrieval"])
api_router.include_router(chat.router, tags=["Repository Chat"])
