
from pydantic import BaseModel, Field


class RepositoryCreate(BaseModel):
    # The service owns GitHub-specific validation so invalid URLs consistently
    # receive the repository API's safe HTTP 400 response.
    repo_url: str = Field(min_length=1, max_length=2048)
