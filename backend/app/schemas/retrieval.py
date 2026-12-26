from typing import Literal

from pydantic import BaseModel, Field


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    commit_id: str | None = Field(default=None, min_length=1)


class RetrievalResult(BaseModel):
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
    content: str
    retrieval_score: float
    retrieval_sources: list[str]
    source_ranks: dict[str, int]
    source_scores: dict[str, float]
    match_type: Literal["exact_identifier", "hybrid", "semantic_neighbor", "keyword"] = "hybrid"
    matched_identifiers: list[str] = Field(default_factory=list)
    matched_fields: list[str] = Field(default_factory=list)
    is_test_file: bool = False
    quality_adjustments: list[str] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    success: bool
    query: str
    repository_id: str
    commit_id: str | None
    results: list[RetrievalResult]
