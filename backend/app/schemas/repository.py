
from pydantic import BaseModel, HttpUrl


class RepositoryCreate(BaseModel):
    repo_url: HttpUrl
