"""Signed-in users: where their data lives, and deleting their account."""

from __future__ import annotations

import hashlib
import json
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
    """Delete a user's data and their Auth0 login. Raises OSError if either fails; safe to retry.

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
    db.unlink(missing_ok=True)
    urlopen(Request(f"{api}users/{quote(sub, safe='')}", method="DELETE",
                    headers={"Authorization": f"Bearer {token}"}), timeout=10).close()
