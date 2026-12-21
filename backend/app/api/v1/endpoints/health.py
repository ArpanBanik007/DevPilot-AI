
from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "DeveloperPilot AI Backend is running"
    }
