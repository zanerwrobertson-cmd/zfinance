"""Signed-in users: where their data lives, and deleting their account."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from .db import DEFAULT_DB


def user_db(sub: str) -> Path:
    """Database for the login provider's user id, hashed so it's safe as a file name."""
    if not sub:
        raise ValueError("missing user id")
    return DEFAULT_DB.parent / "users" / (hashlib.sha256(sub.encode()).hexdigest() + ".db")


def end_sessions(sub: str) -> None:
    """Refuse every login this user made before now, on all devices."""
    marker = user_db(sub).with_suffix(".signed-out")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    for old in marker.parent.glob("*.signed-out"):
        if old.stat().st_mtime < time.time() - 31 * 86400:  # login cookies last 30 days
            old.unlink(missing_ok=True)


def valid_login(claims: Mapping) -> bool:
    """Whether a login's claims identify a user, haven't expired and weren't signed out."""
    sub, issued, expires = claims.get("sub"), claims.get("iat"), claims.get("exp")
    if not (isinstance(sub, str) and sub and isinstance(issued, (int, float)) and isinstance(expires, (int, float))):
        return False
    try:
        signed_out = user_db(sub).with_suffix(".signed-out").stat().st_mtime
    except FileNotFoundError:
        signed_out = 0
    return expires > time.time() and issued > signed_out


def missing_auth(auth: Mapping) -> list[str]:
    """Names of the login settings that are absent, empty or unsafe. Never includes a value."""
    missing = [] if auth.get("redirect_uri") else ["redirect_uri"]
    # Anyone who can guess this secret can log in as any user, so placeholders must not pass.
    secret = str(auth.get("cookie_secret") or "")
    if len(secret) < 32 or len(set(secret)) < 8 or " " in secret:
        missing.append("cookie_secret (needs 32+ random characters)")
    for section in ("google", "email"):
        provider = auth.get(section) or {}
        missing += [f"{section}.{k}" for k in ("client_id", "client_secret", "server_metadata_url")
                    if not provider.get(k)]
    return missing


def delete_account(db: Path, sub: str, provider: Mapping[str, str]) -> None:
    """Delete a user's data and their Auth0 login. Raises OSError if either fails; log in again to retry.

    `provider` is an [auth.*] section of the app's secrets.
    """
    base = provider["server_metadata_url"].removesuffix("/.well-known/openid-configuration")
    api = f"{base}/api/v2/"
    grant = {"grant_type": "client_credentials", "client_id": provider["client_id"],
             "client_secret": provider["client_secret"], "audience": api}
    # Get the token first, so a setup mistake fails before anything is deleted.
    with urlopen(Request(f"{base}/oauth/token", json.dumps(grant).encode(),
                         {"Content-Type": "application/json"}), timeout=10) as r:
        token = json.load(r)["access_token"]
    end_sessions(sub)  # so another open tab can't save data under the deleted account
    for suffix in ("", "-journal", "-wal", "-shm"):  # SQLite leaves these behind after a crash
        Path(f"{db}{suffix}").unlink(missing_ok=True)
    urlopen(Request(f"{api}users/{quote(sub, safe='')}", method="DELETE",
                    headers={"Authorization": f"Bearer {token}"}), timeout=10).close()
