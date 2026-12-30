"""The hosted app: Streamlit behind checks it doesn't make itself. start.py runs this file."""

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
        self.uploading: set[str] = set()

    def over_limit(self, sub: str) -> bool:
        files = dict(runtime.get_instance().uploaded_file_mgr.file_storage)
        sizes = {session: sum(len(f.data) for f in list(held.values())) for session, held in files.items()}
        self.owners = {session: owner for session, owner in self.owners.items() if session in sizes}
        mine = sum(size for session, size in sizes.items() if self.owners.get(session) == sub)
        return mine >= MAX_USER_BYTES or sum(sizes.values()) >= MAX_TOTAL_BYTES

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
        sub = logged_in_user(Request(scope))
        if sub is None:
            return await refuse(403, "Log in first")
        if scope["method"] != "PUT":
            return await self.app(scope, receive, send_with_hsts)
        if sub in self.uploading or self.over_limit(sub):
            return await refuse(429, "Too many uploads. Close other tabs and try again.")
        self.uploading.add(sub)
        try:
            await self.app(scope, receive, send_with_hsts)
            self.owners[scope["path"].split("/")[-2]] = sub  # .../upload_file/<session>/<file>
        finally:
            self.uploading.discard(sub)


app = st.App("app.py", middleware=[Middleware(Guard)])
