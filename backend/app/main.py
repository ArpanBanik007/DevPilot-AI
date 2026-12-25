
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.api.v1.router import api_router
from app.database import (
    connect_to_mongodb,
    create_database_indexes
)
from app.db.milvus import close_milvus_client, create_milvus_client

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    # Connect to MongoDB
    client, db = await connect_to_mongodb()

    # Store connection in FastAPI application state
    app.state.mongo_client = client
    app.state.db = db

    # Create indexes
    await create_database_indexes(db)

    # Mongo-backed routes can work without Milvus configured. Index routes
    # check this state and return a clear 503 instead of pretending to index.
    app.state.milvus_client = None
    app.state.milvus_error = None
    try:
        app.state.milvus_client = await create_milvus_client()
    except Exception as error:
        app.state.milvus_error = type(error).__name__
        logger.warning("Milvus is unavailable during startup (%s)", type(error).__name__)

    print("MongoDB connected successfully!")

    yield

    # Close connection when server stops
    await close_milvus_client(getattr(app.state, "milvus_client", None))
    await client.close()

    print("MongoDB connection closed!")


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description="DeveloperPilot AI Backend API",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(
    api_router,
    prefix=settings.API_V1_PREFIX
)


@app.get("/")
async def root():
    return {
        "message": "Welcome to DeveloperPilot AI Backend"
    }
