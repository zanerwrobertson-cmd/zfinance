import io
import os
import time
from urllib.error import URLError

import pytest

from zfinance import accounts
from zfinance.accounts import delete_account, end_sessions, missing_auth, user_db, valid_login

@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(accounts, "DEFAULT_DB", tmp_path / "data" / "zfinance.db")


PROVIDER = {"client_id": "id", "client_secret": "secret",
            "server_metadata_url": "https://t.auth0.com/.well-known/openid-configuration"}


def test_user_db_is_separate_per_user_and_stays_in_its_folder():
    a, b = user_db("google-oauth2|1"), user_db("../../zfinance")
    assert a != b and a == user_db("google-oauth2|1")
    assert a.parent == b.parent == accounts.DEFAULT_DB.parent / "users"
    with pytest.raises(ValueError):
        user_db("")


def test_missing_auth_names_settings_but_never_values():
    auth = {"redirect_uri": "https://x/oauth2callback", "cookie_secret": "0123456789abcdef" * 2,
            "google": PROVIDER, "email": PROVIDER}
    assert missing_auth(auth) == []
    assert missing_auth(auth | {"cookie_secret": "", "email": {"client_id": "hunter2"}}) == [
        "cookie_secret (needs 32+ random characters)", "email.client_secret", "email.server_metadata_url"]
    assert len(missing_auth({})) == 8


@pytest.mark.parametrize("secret", [
    "REPLACE_ME", "x" * 64, "0123456789abcdef",
    "output of: python -c 'import secrets; print(secrets.token_hex(32))'",  # the README's old example
])
def test_guessable_cookie_secret_is_refused(secret):
    auth = {"redirect_uri": "https://x/oauth2callback", "cookie_secret": secret, "google": PROVIDER, "email": PROVIDER}
    assert missing_auth(auth) == ["cookie_secret (needs 32+ random characters)"]


def test_delete_account_removes_data_and_login(tmp_path, monkeypatch):
    db = tmp_path / "u.db"
    db.touch()
    (tmp_path / "u.db-journal").touch()
    calls = []

    def fake(req, timeout):
        calls.append((req.get_method(), req.full_url, req.get_header("Authorization")))
        return io.BytesIO(b'{"access_token": "tok"}')

    monkeypatch.setattr(accounts, "urlopen", fake)
    delete_account(db, "auth0|1", PROVIDER)
    assert not list(tmp_path.glob("u.db*"))
    assert not valid_login(login("auth0|1"))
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


def login(sub, **changes):
    return {"sub": sub, "iat": time.time() - 60, "exp": time.time() + 60} | changes


def test_signing_out_ends_earlier_logins_for_that_user_only():
    assert valid_login(login("a"))
    end_sessions("a")
    assert not valid_login(login("a"))
    assert valid_login(login("a", iat=time.time() + 1))
    assert valid_login(login("b"))


def test_old_sign_out_markers_are_cleaned_up():
    end_sessions("old")
    marker = user_db("old").with_suffix(".signed-out")
    os.utime(marker, (0, 0))
    end_sessions("new")
    assert not marker.exists() and user_db("new").with_suffix(".signed-out").exists()


@pytest.mark.parametrize("bad", [
    {"exp": time.time() - 1}, {"exp": None}, {"iat": None}, {"sub": None}, {"sub": ""}, {"exp": "9999999999"},
])
def test_incomplete_or_expired_login_is_invalid(bad):
    assert not valid_login(login("a") | bad)
