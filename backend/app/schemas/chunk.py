"""Validated metadata stored for a repository source chunk."""

from datetime import datetime, timezone
import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from bson import ObjectId


class RepositoryChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=64, max_length=64)
    repo_id: str = Field(min_length=24, max_length=24)
    commit_id: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    symbol_name: str | None = None
    symbol_type: str = Field(min_length=1)
    parent_symbol: str | None = None
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    language: str = Field(min_length=1)
    content: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    indexing_status: Literal["pending", "indexing", "indexed", "failed"] = "pending"
    content_hash: str | None = None
    indexed_content_hash: str | None = None
    embedding_model_version: str | None = None
    vector_store: Literal["milvus"] | None = None
    indexed_at: datetime | None = None
    last_error: str | None = None
    retry_count: int = Field(default=0, ge=0)
    indexing_lease_id: str | None = None
    indexing_lease_expires_at: datetime | None = None

    @model_validator(mode="after")
    def populate_content_hash(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(self.content.encode("utf-8")).hexdigest()
        return self

    @field_validator("repo_id")
    @classmethod
    def require_object_id_string(cls, value: str) -> str:
        if not ObjectId.is_valid(value):
            raise ValueError("repo_id must be a MongoDB ObjectId string")
        return value

    @field_validator("created_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value

    @field_validator("end_line")
    @classmethod
    def end_line_after_start(cls, value: int, info):
        start = info.data.get("start_line")
        if start is not None and value < start:
            raise ValueError("end_line must be at least start_line")
        return value
