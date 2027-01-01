"""Authentication, exact-origin, and CSRF dependencies for API routes."""

import hmac

from fastapi import HTTPException, Request, Response

from app.config import settings
from app.services.session_service import (
    AuthenticatedSession,
    InvalidCsrfToken,
    InvalidSession,
    refresh_session_activity,
    validate_csrf,
    validate_session,
)


async def require_authenticated_session(request: Request, response: Response) -> AuthenticatedSession:
    is_unsafe = request.method.upper() not in {"GET", "HEAD", "OPTIONS", "TRACE"}
    if is_unsafe:
        origin = request.headers.get("origin", "").rstrip("/")
        if not origin or not any(hmac.compare_digest(origin, allowed) for allowed in settings.web_origins):
            raise HTTPException(status_code=403, detail="Request origin is not allowed")

    db = getattr(request.app.state, "db", None)
    if db is None:
        raise HTTPException(status_code=503, detail="Authentication storage is unavailable")
    try:
        session = await validate_session(db, request.cookies.get(settings.APP_SESSION_COOKIE_NAME))
    except InvalidSession:
        raise HTTPException(status_code=401, detail="Authentication required") from None

    if is_unsafe:
        try:
            validate_csrf(
                session,
                request.cookies.get(settings.APP_CSRF_COOKIE_NAME),
                request.headers.get("x-csrf-token"),
            )
        except InvalidCsrfToken:
            raise HTTPException(status_code=403, detail="CSRF validation failed") from None

    try:
        session = await refresh_session_activity(db, session)
    except InvalidSession:
        raise HTTPException(status_code=401, detail="Authentication required") from None

    raw_session_cookie = request.cookies.get(settings.APP_SESSION_COOKIE_NAME)
    csrf_cookie = request.cookies.get(settings.APP_CSRF_COOKIE_NAME)
    if raw_session_cookie and csrf_cookie:
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc)
        remaining_idle = max(
            0,
            int((min(session.idle_expires_at, session.absolute_expires_at) - now).total_seconds()),
        )
        if remaining_idle:
            response.set_cookie(
                settings.APP_SESSION_COOKIE_NAME,
                raw_session_cookie,
                max_age=remaining_idle,
                path="/",
                secure=settings.session_cookie_secure,
                httponly=True,
                samesite="lax",
            )
            response.set_cookie(
                settings.APP_CSRF_COOKIE_NAME,
                csrf_cookie,
                max_age=remaining_idle,
                path="/",
                secure=settings.session_cookie_secure,
                httponly=False,
                samesite="strict",
            )
    return session
