
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "DeveloperPilot AI"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: str = "development"

    # Application sessions are server-side. The browser receives only an
    # opaque session cookie; the database stores its hash.
    APP_SESSION_IDLE_SECONDS: int = Field(default=1800, ge=60)
    APP_SESSION_ABSOLUTE_SECONDS: int = Field(default=604800, ge=60)
    APP_SESSION_COOKIE_NAME: str = "developerpilot_session"
    APP_CSRF_COOKIE_NAME: str = "developerpilot_csrf"
    APP_SESSION_COOKIE_SECURE: bool | None = None
    APP_WEB_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000"

    MONGODB_URI: str
    MONGODB_DB_NAME: str = "DevPilot_AI"

    MILVUS_URI: str | None = None
    MILVUS_TOKEN: str | None = None
    GITHUB_TOKEN: str | None = None

    GEMINI_API_KEY: SecretStr | None = None
    GROQ_API_KEY: SecretStr | None = None
    LLM_PROVIDER: Literal["gemini", "groq"] = "gemini"
    GEMINI_MODEL: str = Field(default="gemini-3.8-flash", min_length=1)
    GROQ_MODEL: str = Field(default="openai/gpt-oss-20b", min_length=1)
    LLM_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0, le=300)
    GROQ_FALLBACK_ENABLED: bool = True

    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_MODEL_REVISION: str = "main"
    EMBEDDING_BATCH_SIZE: int = Field(default=32, ge=1, le=512)
    INDEXING_BATCH_SIZE: int = Field(default=64, ge=1, le=512)
    INDEXING_LEASE_SECONDS: int = Field(default=300, ge=30)
    INDEXING_MAX_RETRIES: int = Field(default=5, ge=1)

    RETRIEVAL_TOP_K: int = Field(default=10, ge=1, le=100)
    RETRIEVAL_CANDIDATE_MULTIPLIER: int = Field(default=4, ge=1, le=20)
    CHAT_CONTEXT_MAX_UTF8_BYTES: int = Field(default=32768, gt=0)
    RRF_K: int = Field(default=60, ge=1)
    BM25_CACHE_MAX_REPOSITORIES: int = Field(default=8, ge=1, le=128)
    RERANKER_ENABLED: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @property
    def session_cookie_secure(self) -> bool:
        """Use secure cookies by default outside local development."""
        if self.APP_SESSION_COOKIE_SECURE is not None:
            return self.APP_SESSION_COOKIE_SECURE
        return self.ENVIRONMENT.lower() not in {"development", "local", "test"}

    @property
    def web_origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.APP_WEB_ORIGINS.split(",") if origin.strip()]

    @model_validator(mode="after")
    def validate_session_lifetimes(self):
        if self.APP_SESSION_ABSOLUTE_SECONDS < self.APP_SESSION_IDLE_SECONDS:
            raise ValueError("APP_SESSION_ABSOLUTE_SECONDS must be at least APP_SESSION_IDLE_SECONDS")
        if (
            self.ENVIRONMENT.lower() not in {"development", "local", "test"}
            and self.APP_SESSION_COOKIE_SECURE is False
        ):
            raise ValueError("APP_SESSION_COOKIE_SECURE cannot be disabled outside local development")
        return self


settings = Settings()
