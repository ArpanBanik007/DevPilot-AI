
from pymongo import AsyncMongoClient, ASCENDING, DESCENDING
from pymongo.server_api import ServerApi

from app.config import settings

async def connect_to_mongodb():
    # Create MongoDB client
    client = AsyncMongoClient(
        settings.MONGODB_URI,
        server_api=ServerApi("1")
    )

    # Test connection
    await client.admin.command("ping")

    # Select database
    db = client[settings.MONGODB_DB_NAME]

    return client, db


async def create_database_indexes(db):

    # Users collection
    await db.users.create_index(
        [("email", ASCENDING)],
        unique=True
    )

    # Repositories collection
    await db.repositories.create_index(
        [
            ("user_id", ASCENDING),
            ("repo_url", ASCENDING)
        ],
        unique=True
    )

    # Conversations collection
    await db.conversations.create_index(
        [
            ("user_id", ASCENDING),
            ("updated_at", DESCENDING)
        ]
    )

    # Messages collection
    await db.messages.create_index(
        [
            ("conversation_id", ASCENDING),
            ("created_at", ASCENDING)
        ]
    )

    # Indexing jobs collection
    await db.indexing_jobs.create_index(
        [
            ("status", ASCENDING),
            ("created_at", DESCENDING)
        ]
    )

    # Test runs collection
    await db.test_runs.create_index(
        [
            ("repository_id", ASCENDING),
            ("created_at", DESCENDING)
        ]
    )

    # Evaluations collection
    await db.evaluations.create_index(
        [("test_run_id", ASCENDING)]
    )

    # Repository source chunks: stable IDs make repeated commit ingestion idempotent.
    await db.repository_chunks.create_index(
        [("chunk_id", ASCENDING)],
        unique=True,
        name="repository_chunk_id_unique",
    )
    await db.repository_chunks.create_index(
        [
            ("repo_id", ASCENDING),
            ("commit_id", ASCENDING),
            ("file_path", ASCENDING),
            ("start_line", ASCENDING),
        ],
        name="repository_commit_file_line",
    )
    await db.repository_chunks.create_index(
        [
            ("repo_id", ASCENDING),
            ("commit_id", ASCENDING),
            ("indexing_status", ASCENDING),
            ("embedding_model_version", ASCENDING),
        ],
        name="repository_chunk_index_claim",
    )

    # Only jobs with a commit SHA participate, preserving compatibility with
    # any earlier indexing-job documents that predate repository ingestion.
    await db.indexing_jobs.create_index(
        [("repository_id", ASCENDING), ("commit_id", ASCENDING)],
        unique=True,
        partialFilterExpression={"commit_id": {"$type": "string"}},
        name="repository_commit_job_unique",
    )
