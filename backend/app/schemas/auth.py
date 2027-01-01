"""Application identity and server-side session data models."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class UserIdentity(BaseModel):
    """Minimal application user identity; GitHub sign-in populates this later."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(min_length=1)
    github_user_id: int = Field(gt=0)
    github_login: str = Field(min_length=1, max_length=100)
    created_at: datetime
    updated_at: datetime


class SessionRecord(BaseModel):
    """Persisted session fields. Raw cookie and CSRF tokens are never stored."""

    model_config = ConfigDict(extra="forbid")

    session_id_hash: str = Field(min_length=64, max_length=64)
    user_id: str = Field(min_length=1)
    github_user_id: int = Field(gt=0)
    github_login: str = Field(min_length=1, max_length=100)
    csrf_token_hash: str = Field(min_length=64, max_length=64)
    created_at: datetime
    last_seen_at: datetime
    idle_expires_at: datetime
    absolute_expires_at: datetime
    revoked_at: datetime | None = None


class SessionView(BaseModel):
    """Safe current-session response for the frontend."""

    user_id: str
    github_user_id: int
    github_login: str
    csrf_token: str


class LogoutResponse(BaseModel):
    status: str = "logged_out"
