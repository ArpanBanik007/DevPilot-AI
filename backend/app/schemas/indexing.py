from pydantic import BaseModel, Field


class IndexingRequest(BaseModel):
    commit_id: str | None = Field(default=None, min_length=1)


class IndexingResponse(BaseModel):
    success: bool
    status: str
    repository_id: str
    commit_id: str
    embedding_model_version: str
    claimed: int = 0
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    batches: int = 0
