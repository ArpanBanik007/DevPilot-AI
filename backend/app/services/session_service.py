"""Server-side opaque application sessions and CSRF token validation."""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets

from app.config import settings


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CreatedSession:
    session_cookie: str
    csrf_token: str
    record: dict


@dataclass(frozen=True)
class AuthenticatedSession:
    user_id: str
    github_user_id: int
    github_login: str
    session_id_hash: str
    csrf_token_hash: str
    idle_expires_at: datetime
    absolute_expires_at: datetime


class InvalidSession(Exception):
    """Cookie is absent, expired, revoked, or no longer maps to an active user."""


class InvalidCsrfToken(Exception):
    """Request does not prove possession of the session's CSRF token."""


async def create_session(db, *, user_id: str, github_user_id: int, github_login: str) -> CreatedSession:
    now = datetime.now(timezone.utc)
    session_cookie = secrets.token_urlsafe(32)
    csrf_token = secrets.token_urlsafe(32)
    record = {
        "session_id_hash": _digest(session_cookie),
        "user_id": user_id,
        "github_user_id": github_user_id,
        "github_login": github_login,
        "csrf_token_hash": _digest(csrf_token),
        "created_at": now,
        "last_seen_at": now,
        "idle_expires_at": now + timedelta(seconds=settings.APP_SESSION_IDLE_SECONDS),
        "absolute_expires_at": now + timedelta(seconds=settings.APP_SESSION_ABSOLUTE_SECONDS),
        "revoked_at": None,
    }
    await db.sessions.insert_one(record)
    return CreatedSession(session_cookie=session_cookie, csrf_token=csrf_token, record=record)


async def validate_session(db, session_cookie: str | None) -> AuthenticatedSession:
    if not session_cookie:
        raise InvalidSession
    session_hash = _digest(session_cookie)
    record = await db.sessions.find_one({"session_id_hash": session_hash, "revoked_at": None})
    if not record:
        raise InvalidSession

    now = datetime.now(timezone.utc)
    idle_expiry = _utc(record["idle_expires_at"])
    absolute_expiry = _utc(record["absolute_expires_at"])
    if now >= idle_expiry or now >= absolute_expiry:
        raise InvalidSession

    user_id = str(record["user_id"])
    user = await db.users.find_one({"_id": user_id, "disabled_at": None})
    if not user:
        raise InvalidSession

    return AuthenticatedSession(
        user_id=user_id,
        github_user_id=int(record.get("github_user_id", user.get("github_user_id", 0))),
        github_login=str(record.get("github_login", user.get("github_login", ""))),
        session_id_hash=session_hash,
        csrf_token_hash=str(record["csrf_token_hash"]),
        idle_expires_at=idle_expiry,
        absolute_expires_at=absolute_expiry,
    )


async def refresh_session_activity(db, session: AuthenticatedSession) -> AuthenticatedSession:
    """Atomically extend idle expiry only while the session remains live."""
    now = datetime.now(timezone.utc)
    absolute_expiry = _utc(session.absolute_expires_at)
    idle_expiry = _utc(session.idle_expires_at)
    if now >= idle_expiry or now >= absolute_expiry:
        raise InvalidSession

    new_idle_expiry = min(
        now + timedelta(seconds=settings.APP_SESSION_IDLE_SECONDS),
        absolute_expiry,
    )
    result = await db.sessions.update_one(
        {
            "session_id_hash": session.session_id_hash,
            "revoked_at": None,
            "idle_expires_at": {"$gt": now},
            "absolute_expires_at": {"$gt": now},
        },
        {"$set": {"last_seen_at": now, "idle_expires_at": new_idle_expiry}},
    )
    if result.matched_count != 1:
        raise InvalidSession
    return replace(session, idle_expires_at=new_idle_expiry)


def validate_csrf(session: AuthenticatedSession, cookie_token: str | None, header_token: str | None) -> None:
    if not cookie_token or not header_token:
        raise InvalidCsrfToken
    if not hmac.compare_digest(cookie_token, header_token):
        raise InvalidCsrfToken
    if not hmac.compare_digest(_digest(cookie_token), session.csrf_token_hash):
        raise InvalidCsrfToken


async def revoke_session(db, session: AuthenticatedSession) -> None:
    result = await db.sessions.update_one(
        {"session_id_hash": session.session_id_hash, "revoked_at": None},
        {"$set": {"revoked_at": datetime.now(timezone.utc)}},
    )
    if result.matched_count != 1:
        raise InvalidSession


def set_session_cookies(response, session_cookie: str, csrf_token: str) -> None:
    """Set cookies for a session created by a future sign-in callback."""
    response.set_cookie(
        settings.APP_SESSION_COOKIE_NAME,
        session_cookie,
        max_age=settings.APP_SESSION_IDLE_SECONDS,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite="lax",
    )
    response.set_cookie(
        settings.APP_CSRF_COOKIE_NAME,
        csrf_token,
        max_age=settings.APP_SESSION_IDLE_SECONDS,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=False,
        samesite="strict",
    )
