import unittest
import hashlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException, Response
from starlette.requests import Request

from app.api.dependencies import require_authenticated_session
from app.api.v1.endpoints.auth import get_session, logout
from app.config import settings
from app.config import Settings
from app.services.session_service import (
    AuthenticatedSession,
    InvalidCsrfToken,
    InvalidSession,
    create_session,
    refresh_session_activity,
    revoke_session,
    set_session_cookies,
    validate_csrf,
    validate_session,
)


def run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked auth coroutine unexpectedly suspended")


class FakeCollection:
    def __init__(self, document=None):
        self.document = document
        self.inserted = None
        self.updates = []
        self.query = None
        self.revoke_after_find = False

    @staticmethod
    def matches(document, query):
        for key, expected in query.items():
            actual = document.get(key)
            if isinstance(expected, dict) and "$gt" in expected:
                if actual is None or actual <= expected["$gt"]:
                    return False
            elif actual != expected:
                return False
        return True

    async def insert_one(self, document):
        self.inserted = document.copy()
        self.document = document.copy()
        return SimpleNamespace(inserted_id="session-id")

    async def find_one(self, query, projection=None):
        self.query = query
        if self.document and self.matches(self.document, query):
            result = self.document.copy()
            if self.revoke_after_find:
                self.document["revoked_at"] = datetime.now(timezone.utc)
            return result
        return None

    async def update_one(self, query, update):
        self.updates.append((query, update))
        matched = bool(self.document and self.matches(self.document, query))
        if matched:
            self.document.update(update.get("$set", {}))
        return SimpleNamespace(matched_count=int(matched))


def make_db(session_document=None, user_document=None):
    return SimpleNamespace(
        sessions=FakeCollection(session_document),
        users=FakeCollection(user_document or {"_id": "user-1", "github_user_id": 123, "github_login": "dev"}),
    )


def make_request(db, method="GET", headers=(), cookies=None):
    cookie_header = "; ".join(f"{key}={value}" for key, value in (cookies or {}).items())
    all_headers = list(headers)
    if cookie_header:
        all_headers.append((b"cookie", cookie_header.encode()))
    request = Request({"type": "http", "method": method, "headers": all_headers, "path": "/api/v1/auth/session"})
    request.scope["app"] = SimpleNamespace(state=SimpleNamespace(db=db))
    return request


class SessionServiceTests(unittest.TestCase):
    def test_production_rejects_insecure_cookie_configuration(self):
        with self.assertRaises(ValueError):
            Settings(
                MONGODB_URI="mongodb://localhost/test",
                ENVIRONMENT="production",
                APP_SESSION_COOKIE_SECURE=False,
            )

    def test_absolute_lifetime_cannot_be_shorter_than_idle_lifetime(self):
        with self.assertRaises(ValueError):
            Settings(
                MONGODB_URI="mongodb://localhost/test",
                APP_SESSION_IDLE_SECONDS=900,
                APP_SESSION_ABSOLUTE_SECONDS=600,
            )

    def test_creation_stores_only_hashes_and_applies_30m_idle_7d_absolute_defaults(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        stored = db.sessions.inserted
        self.assertNotEqual(created.session_cookie, stored["session_id_hash"])
        self.assertNotEqual(created.csrf_token, stored["csrf_token_hash"])
        self.assertNotIn(created.session_cookie, repr(stored))
        self.assertNotIn(created.csrf_token, repr(stored))
        self.assertEqual((stored["idle_expires_at"] - stored["created_at"]).total_seconds(), 1800)
        self.assertEqual((stored["absolute_expires_at"] - stored["created_at"]).total_seconds(), 604800)

    def test_valid_session_touches_idle_expiry_without_passing_absolute_expiry(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        session = run_immediate(validate_session(db, created.session_cookie))
        session = run_immediate(refresh_session_activity(db, session))
        self.assertEqual(session.user_id, "user-1")
        self.assertEqual(len(db.sessions.updates), 1)
        self.assertLessEqual(session.idle_expires_at, session.absolute_expires_at)

    def test_missing_revoked_and_expired_sessions_are_rejected(self):
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(make_db(), None))

        now = datetime.now(timezone.utc)
        expired = {
            "session_id_hash": "a" * 64,
            "user_id": "user-1",
            "csrf_token_hash": "b" * 64,
            "created_at": now - timedelta(days=8),
            "last_seen_at": now - timedelta(days=8),
            "idle_expires_at": now - timedelta(seconds=1),
            "absolute_expires_at": now + timedelta(days=1),
            "revoked_at": None,
        }
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(make_db(expired), "cookie"))

        absolute_expired = {**expired, "idle_expires_at": now + timedelta(hours=1),
                            "absolute_expires_at": now - timedelta(seconds=1)}
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(make_db(absolute_expired), "cookie"))

    def test_revoked_session_cannot_be_reused(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        active = run_immediate(validate_session(db, created.session_cookie))
        run_immediate(revoke_session(db, active))
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(db, created.session_cookie))

    def test_disabled_or_missing_user_invalidates_session(self):
        db = make_db(user_document=None)
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        db.users.document = None
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(db, created.session_cookie))

    def test_csrf_requires_matching_cookie_header_and_session_hash(self):
        session = AuthenticatedSession(
            user_id="user-1", github_user_id=123, github_login="dev",
            session_id_hash="a" * 64,
            csrf_token_hash=hashlib.sha256(b"csrf").hexdigest(),
            idle_expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
            absolute_expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        )
        validate_csrf(session, "csrf", "csrf")
        for cookie, header in ((None, "csrf"), ("csrf", None), ("csrf", "other"), ("other", "other")):
            with self.subTest(cookie=cookie, header=header), self.assertRaises(InvalidCsrfToken):
                validate_csrf(session, cookie, header)

    def test_created_session_cookies_have_approved_security_flags(self):
        response = Response()
        set_session_cookies(response, "opaque-session", "csrf-value")
        cookies = response.headers.getlist("set-cookie")
        session_cookie = next(value for value in cookies if value.startswith(f"{settings.APP_SESSION_COOKIE_NAME}="))
        csrf_cookie = next(value for value in cookies if value.startswith(f"{settings.APP_CSRF_COOKIE_NAME}="))
        self.assertIn("HttpOnly", session_cookie)
        self.assertIn("SameSite=lax", session_cookie)
        self.assertIn("SameSite=strict", csrf_cookie)
        self.assertNotIn("HttpOnly", csrf_cookie)

    def test_production_session_cookies_are_secure(self):
        response = Response()
        with patch.object(settings, "ENVIRONMENT", "production"), \
             patch.object(settings, "APP_SESSION_COOKIE_SECURE", None):
            set_session_cookies(response, "opaque-session", "csrf-value")
        self.assertTrue(all("Secure" in value for value in response.headers.getlist("set-cookie")))

    def test_multiple_refreshes_never_extend_absolute_expiry(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        absolute_expiry = datetime.now(timezone.utc) + timedelta(minutes=5)
        db.sessions.document["absolute_expires_at"] = absolute_expiry
        session = run_immediate(validate_session(db, created.session_cookie))
        session = run_immediate(refresh_session_activity(db, session))
        first_idle = session.idle_expires_at
        session = run_immediate(refresh_session_activity(db, session))
        self.assertEqual(session.absolute_expires_at, absolute_expiry)
        self.assertLessEqual(session.idle_expires_at, absolute_expiry)
        self.assertLessEqual(first_idle, absolute_expiry)

    def test_zero_match_during_refresh_rejects_revoked_session_race(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        db.sessions.revoke_after_find = True
        request = make_request(
            db,
            "POST",
            headers=[(b"origin", settings.web_origins[0].encode()),
                     (b"x-csrf-token", created.csrf_token.encode())],
            cookies={settings.APP_SESSION_COOKIE_NAME: created.session_cookie,
                     settings.APP_CSRF_COOKIE_NAME: created.csrf_token},
        )
        with self.assertRaises(HTTPException) as raised:
            run_immediate(require_authenticated_session(request, Response()))
        self.assertEqual(raised.exception.status_code, 401)


class AuthDependencyAndEndpointTests(unittest.TestCase):
    def _active_db_and_tokens(self):
        db = make_db()
        created = run_immediate(create_session(db, user_id="user-1", github_user_id=123, github_login="dev"))
        return db, created

    def test_mutation_requires_allowed_origin_and_csrf(self):
        db, created = self._active_db_and_tokens()
        cookies = {settings.APP_SESSION_COOKIE_NAME: created.session_cookie, settings.APP_CSRF_COOKIE_NAME: created.csrf_token}
        request = make_request(db, "POST", cookies=cookies)
        with self.assertRaises(HTTPException) as missing_origin:
            run_immediate(require_authenticated_session(request, Response()))
        self.assertEqual(missing_origin.exception.status_code, 403)
        self.assertEqual(db.sessions.updates, [])

        request = make_request(db, "POST", headers=[(b"origin", b"https://evil.invalid"), (b"x-csrf-token", created.csrf_token)], cookies=cookies)
        with self.assertRaises(HTTPException) as wrong_origin:
            run_immediate(require_authenticated_session(request, Response()))
        self.assertEqual(wrong_origin.exception.status_code, 403)
        self.assertEqual(db.sessions.updates, [])

        request = make_request(db, "POST", headers=[(b"origin", settings.web_origins[0].encode()), (b"x-csrf-token", b"bad")], cookies=cookies)
        with self.assertRaises(HTTPException) as wrong_csrf:
            run_immediate(require_authenticated_session(request, Response()))
        self.assertEqual(wrong_csrf.exception.status_code, 403)
        self.assertEqual(db.sessions.updates, [])

    def test_valid_origin_and_csrf_refresh_authenticated_session(self):
        db, created = self._active_db_and_tokens()
        request = make_request(
            db,
            "POST",
            headers=[(b"origin", settings.web_origins[0].encode()), (b"x-csrf-token", created.csrf_token.encode())],
            cookies={settings.APP_SESSION_COOKIE_NAME: created.session_cookie,
                     settings.APP_CSRF_COOKIE_NAME: created.csrf_token},
        )
        response = Response()
        session = run_immediate(require_authenticated_session(request, response))
        self.assertEqual(session.user_id, "user-1")
        self.assertEqual(len(db.sessions.updates), 1)
        self.assertEqual(len(response.headers.getlist("set-cookie")), 2)

    def test_session_view_returns_identity_and_csrf_cookie(self):
        db, created = self._active_db_and_tokens()
        request = make_request(db, "GET", cookies={
            settings.APP_SESSION_COOKIE_NAME: created.session_cookie,
            settings.APP_CSRF_COOKIE_NAME: created.csrf_token,
        })
        session = run_immediate(validate_session(db, created.session_cookie))
        view = run_immediate(get_session(request, session))
        self.assertEqual(view.user_id, "user-1")
        self.assertEqual(view.github_login, "dev")
        self.assertEqual(view.csrf_token, created.csrf_token)

    def test_logout_revokes_session_and_clears_both_cookies(self):
        db, created = self._active_db_and_tokens()
        request = make_request(db, "POST", cookies={settings.APP_SESSION_COOKIE_NAME: created.session_cookie})
        session = AuthenticatedSession(
            user_id="user-1", github_user_id=123, github_login="dev",
            session_id_hash=created.record["session_id_hash"],
            csrf_token_hash=created.record["csrf_token_hash"],
            idle_expires_at=created.record["idle_expires_at"],
            absolute_expires_at=created.record["absolute_expires_at"],
        )
        response = Response()
        result = run_immediate(logout(request, response, session))
        self.assertEqual(result.status, "logged_out")
        self.assertIsNotNone(db.sessions.document["revoked_at"])
        clear_cookies = response.headers.getlist("set-cookie")
        self.assertEqual(len(clear_cookies), 2)
        self.assertIn("HttpOnly", clear_cookies[0])
        self.assertIn("Max-Age=0", clear_cookies[0])
        self.assertIn("Max-Age=0", clear_cookies[1])
        with self.assertRaises(InvalidSession):
            run_immediate(validate_session(db, created.session_cookie))

    def test_session_and_logout_routes_are_registered(self):
        from app.main import app

        paths = app.openapi()["paths"]
        self.assertIn("/api/v1/auth/session", paths)
        self.assertIn("/api/v1/auth/logout", paths)


if __name__ == "__main__":
    unittest.main()
