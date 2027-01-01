"""Session inspection and logout endpoints; sign-in is added in a later step."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.dependencies import require_authenticated_session
from app.config import settings
from app.schemas.auth import LogoutResponse, SessionView
from app.services.session_service import (
    AuthenticatedSession,
    InvalidCsrfToken,
    revoke_session,
    validate_csrf,
)

router = APIRouter()


@router.get("/auth/session", response_model=SessionView)
async def get_session(request: Request, session: AuthenticatedSession = Depends(require_authenticated_session)):
    csrf_token = request.cookies.get(settings.APP_CSRF_COOKIE_NAME, "")
    try:
        validate_csrf(session, csrf_token, csrf_token)
    except InvalidCsrfToken:
        raise HTTPException(status_code=403, detail="CSRF validation failed") from None
    return SessionView(
        user_id=session.user_id,
        github_user_id=session.github_user_id,
        github_login=session.github_login,
        csrf_token=csrf_token,
    )


@router.post("/auth/logout", response_model=LogoutResponse)
async def logout(
    request: Request,
    response: Response,
    session: AuthenticatedSession = Depends(require_authenticated_session),
):
    await revoke_session(request.app.state.db, session)
    response.delete_cookie(
        settings.APP_SESSION_COOKIE_NAME,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=True,
        samesite="lax",
    )
    response.delete_cookie(
        settings.APP_CSRF_COOKIE_NAME,
        path="/",
        secure=settings.session_cookie_secure,
        httponly=False,
        samesite="strict",
    )
    return LogoutResponse()
