"""Request and response schemas for repository-grounded chat."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=4000)
    commit_id: str | None = Field(default=None, min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=100)


class ChatCitation(BaseModel):
    chunk_id: str
    file_path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_type: str | None = None
    parent_symbol: str | None = None


class ChatSource(BaseModel):
    chunk_id: str
    repo_id: str
    commit_id: str
    file_path: str
    language: str
    symbol_name: str | None = None
    symbol_type: str
    parent_symbol: str | None = None
    start_line: int
    end_line: int


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "abstained"]
    answer: str
    repository_id: str
    commit_id: str | None
    evidence_status: Literal["supported", "partial", "insufficient", "integrity_error"]
    citations: list[ChatCitation] = Field(default_factory=list)
    sources: list[ChatSource] = Field(default_factory=list)
    token_count: None = None
    error_reason: str | None = None
