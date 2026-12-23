
from fastapi import APIRouter

from app.api.v1.endpoints import (
    health,
    db_health,
    repositories,
    ingestion,
)


api_router = APIRouter()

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
