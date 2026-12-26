
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "DeveloperPilot AI"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: str = "development"

    MONGODB_URI: str
    MONGODB_DB_NAME: str = "DevPilot_AI"

    MILVUS_URI: str | None = None
    MILVUS_TOKEN: str | None = None
    GITHUB_TOKEN: str | None = None

    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_MODEL_REVISION: str = "main"
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=512)
    INDEXING_BATCH_SIZE: int = Field(default=64, ge=1, le=512)
    INDEXING_LEASE_SECONDS: int = Field(default=300, ge=30)
    INDEXING_MAX_RETRIES: int = Field(default=5, ge=1)

    RETRIEVAL_TOP_K: int = Field(default=10, ge=1, le=100)
    RETRIEVAL_CANDIDATE_MULTIPLIER: int = Field(default=4, ge=1, le=20)
    RRF_K: int = Field(default=60, ge=1)
    BM25_CACHE_MAX_REPOSITORIES: int = Field(default=8, ge=1, le=128)
    RERANKER_ENABLED: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
