import io
from urllib.error import URLError

import pytest

from zfinance import accounts
from zfinance.accounts import delete_account, user_db
from zfinance.db import DEFAULT_DB

PROVIDER = {"client_id": "id", "client_secret": "secret",
            "server_metadata_url": "https://t.auth0.com/.well-known/openid-configuration"}


def test_user_db_is_separate_per_user_and_stays_in_its_folder():
    a, b = user_db("google-oauth2|1"), user_db("../../zfinance")
    assert a != b and a == user_db("google-oauth2|1")
    assert a.parent == b.parent == DEFAULT_DB.parent / "users"
    with pytest.raises(ValueError):
        user_db("")


def test_delete_account_removes_data_and_login(tmp_path, monkeypatch):
    db = tmp_path / "u.db"
    db.touch()
    calls = []

    def fake(req, timeout):
        calls.append((req.get_method(), req.full_url, req.get_header("Authorization")))
        return io.BytesIO(b'{"access_token": "tok"}')

    monkeypatch.setattr(accounts, "urlopen", fake)
    delete_account(db, "auth0|1", PROVIDER)
    assert not db.exists()
    assert calls == [("POST", "https://t.auth0.com/oauth/token", None),
                     ("DELETE", "https://t.auth0.com/api/v2/users/auth0%7C1", "Bearer tok")]


def test_delete_account_keeps_data_when_auth0_refuses_the_app(tmp_path, monkeypatch):
    db = tmp_path / "u.db"
    db.touch()

    def fake(req, timeout):
        raise URLError("denied")

    monkeypatch.setattr(accounts, "urlopen", fake)
    with pytest.raises(OSError):
        delete_account(db, "auth0|1", PROVIDER)
    assert db.exists()
