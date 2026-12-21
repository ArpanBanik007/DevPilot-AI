
from fastapi import APIRouter, Request, HTTPException

router = APIRouter()


@router.get("/database/health")
async def database_health(request: Request):

    try:
        db = request.app.state.db

        await db.command("ping")

        return {
            "status": "ok",
            "database": "connected",
            "database_name": db.name
        }

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed"
        )
