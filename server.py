"""The hosted app: Streamlit behind checks it doesn't make itself. start.py runs this file."""

import asyncio
import json

import streamlit as st
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from streamlit import runtime
from streamlit.web.server.starlette.starlette_websocket import USER_COOKIE_NAME, _get_signed_cookie_with_chunks

from zfinance.accounts import valid_login

MB = 1024 * 1024
MAX_USER_BYTES = 30 * MB  # uploads held in memory for one user, across all their tabs
MAX_TOTAL_BYTES = 200 * MB
MAX_FILE_BYTES = 10 * MB  # server.maxUploadSize in .streamlit/config.toml
UPLOAD_SECONDS = 120  # stalled uploads hold back space other people need


def logged_in_user(request: Request) -> str | None:
    """The user id in the request's signed login cookie, if that login is still valid."""
    raw = _get_signed_cookie_with_chunks(request.cookies, USER_COOKIE_NAME)
    claims = json.loads(raw) if raw else {}
    return claims["sub"] if valid_login(claims) else None


class Guard:
    """Requires a login to send anything, limits upload memory, hides metrics and forces HTTPS."""

    def __init__(self, app):
        self.app = app
        self.owners: dict[str, str] = {}  # Streamlit session id -> user id
        self.pending: dict[str, int] = {}  # user id -> bytes being uploaded right now

    def over_limit(self, sub: str, size: int) -> bool:
        files = dict(runtime.get_instance().uploaded_file_mgr.file_storage)
        sizes = {session: sum(len(f.data) for f in list(held.values())) for session, held in files.items()}
        self.owners = {session: owner for session, owner in self.owners.items() if session in sizes}
        mine = sum(size for session, size in sizes.items() if self.owners.get(session) == sub)
        return (mine + self.pending.get(sub, 0) + size > MAX_USER_BYTES
                or sum(sizes.values()) + sum(self.pending.values()) + size > MAX_TOTAL_BYTES)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_hsts(message):
            if message["type"] == "http.response.start":  # browsers ignore this header over plain HTTP
                message["headers"] = [*message["headers"], (b"strict-transport-security", b"max-age=31536000")]
            await send(message)

        async def refuse(status: int, reason: str):
            await PlainTextResponse(reason, status)(scope, receive, send_with_hsts)

        if scope["path"].rstrip("/").endswith("/metrics"):
            return await refuse(404, "Not found")
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send_with_hsts)
        request = Request(scope)
        sub = logged_in_user(request)
        if sub is None:
            return await refuse(403, "Log in first")
        if scope["method"] != "PUT":
            return await self.app(scope, receive, send_with_hsts)
        length = request.headers.get("content-length", "")
        # Chunked uploads don't say how big they are, and any length sent with one is ignored, so can be false.
        known = length.isdecimal() and "transfer-encoding" not in request.headers
        size = int(length) if known else MAX_FILE_BYTES
        if self.over_limit(sub, size):
            return await refuse(429, "Too many uploads. Remove some files and try again.")
        self.pending[sub] = self.pending.get(sub, 0) + size
        try:
            async with asyncio.timeout(UPLOAD_SECONDS):
                await self.app(scope, receive, send_with_hsts)
            self.owners[scope["path"].split("/")[-2]] = sub  # .../upload_file/<session>/<file>
        except TimeoutError:
            return await refuse(408, "The upload took too long. Try again.")
        finally:
            self.pending[sub] -= size
            if not self.pending[sub]:
                del self.pending[sub]


app = st.App("app.py", middleware=[Middleware(Guard)])
