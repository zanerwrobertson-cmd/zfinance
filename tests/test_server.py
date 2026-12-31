import asyncio
import json
import time
from types import SimpleNamespace

import pytest

import server
from zfinance import accounts

UPLOAD = "/_stcore/upload_file/session1/file1"


@pytest.fixture
def send(tmp_path, monkeypatch):
    """Send a request through the guard: (status, headers). The app behind it answers 200."""
    monkeypatch.setattr(accounts, "DEFAULT_DB", tmp_path / "zfinance.db")
    monkeypatch.setattr(server, "_get_signed_cookie_with_chunks",
                        lambda cookies, name: cookies.get("login", "").encode("latin-1") or None)
    storage = {}
    manager = SimpleNamespace(uploaded_file_mgr=SimpleNamespace(file_storage=storage))
    monkeypatch.setattr(server.runtime, "get_instance", lambda: manager)

    async def app(scope, receive, send):
        await asyncio.sleep(0)  # let simultaneous uploads overlap
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    guard = server.Guard(app)

    def request(method, path, sub=None, size=1000, at_once=1, chunked=False, **claims):
        login = {"sub": sub, "iat": time.time() - 9, "exp": time.time() + 9} | claims
        cookie = "login=" + json.dumps(login, separators=(",", ":")).replace(",", "\\054").replace('"', "\\042")
        headers = [(b"cookie", f'login="{cookie[6:]}"'.encode())] if sub else []
        headers.append((b"content-length", str(size).encode()))
        if chunked:
            headers.append((b"transfer-encoding", b"chunked"))
        scope = {"type": "http", "method": method, "path": path, "headers": headers, "query_string": b""}

        async def one():
            sent = []

            async def collect(message):
                sent.append(message)

            await guard(dict(scope), None, collect)
            return sent[0]["status"], dict(sent[0]["headers"])

        async def every():
            return await asyncio.gather(*(one() for _ in range(at_once)))

        results = asyncio.run(every())
        assert not guard.pending
        return results[0] if at_once == 1 else [status for status, _ in results]

    request.storage = storage
    return request


def test_sending_anything_needs_a_valid_login(send):
    assert send("PUT", UPLOAD)[0] == 403
    assert send("DELETE", UPLOAD)[0] == 403
    assert send("PUT", UPLOAD, sub="a", exp=1)[0] == 403
    assert send("PUT", UPLOAD, sub="a")[0] == 200
    accounts.end_sessions("a")
    assert send("PUT", UPLOAD, sub="a")[0] == 403


def test_upload_memory_is_limited_per_user_and_in_total(send):
    big = SimpleNamespace(data=bytes(server.MAX_USER_BYTES - 500))
    assert send("PUT", UPLOAD, sub="a")[0] == 200
    send.storage["session1"] = {"file1": big}
    assert send("PUT", UPLOAD, sub="a")[0] == 429
    assert send("PUT", "/_stcore/upload_file/session2/f", sub="b")[0] == 200
    send.storage["others"] = {str(i): big for i in range(server.MAX_TOTAL_BYTES // server.MAX_USER_BYTES)}
    assert send("PUT", "/_stcore/upload_file/session2/f", sub="b")[0] == 429


def test_metrics_are_hidden_and_https_is_forced(send):
    assert send("GET", "/_stcore/metrics", sub="a")[0] == 404
    status, headers = send("GET", "/")
    assert status == 200 and b"strict-transport-security" in headers


def test_several_files_can_upload_at_once_within_the_limit(send):
    assert send("PUT", UPLOAD, sub="a", at_once=12) == [200] * 12
    assert send("PUT", UPLOAD, sub="a", size=server.MAX_FILE_BYTES, at_once=4) == [200, 200, 200, 429]


def test_a_false_size_cannot_bypass_the_limit(send):
    assert send("PUT", UPLOAD, sub="a", size=1, chunked=True, at_once=4) == [200, 200, 200, 429]


def test_stalled_uploads_are_cut_off(send, monkeypatch):
    monkeypatch.setattr(server, "UPLOAD_SECONDS", -1)
    assert send("PUT", UPLOAD, sub="a")[0] == 408
