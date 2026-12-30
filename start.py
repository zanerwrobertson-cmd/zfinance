"""Production entry point: write the secrets file from the environment, then run the app."""

import os
import sys
import tomllib
from pathlib import Path

from zfinance.accounts import missing_auth

ROOT = Path(__file__).resolve().parent
SECRETS = ROOT / ".streamlit" / "secrets.toml"


def main() -> None:
    text = os.environ.get("STREAMLIT_SECRETS_TOML", "")
    if not text.strip():
        sys.exit("STREAMLIT_SECRETS_TOML is not set.")
    try:
        auth = tomllib.loads(text).get("auth", {})
    except tomllib.TOMLDecodeError:  # its message can quote the file, so don't print it
        sys.exit("STREAMLIT_SECRETS_TOML is not valid TOML.")
    # Without a volume here, Railway erases user data on every deploy.
    if "RAILWAY_PROJECT_ID" in os.environ and os.environ.get("RAILWAY_VOLUME_MOUNT_PATH") != str(ROOT / "data"):
        sys.exit(f"Mount a Railway volume at {ROOT / 'data'}.")
    if missing := missing_auth(auth):
        sys.exit(f"Missing or unsafe in STREAMLIT_SECRETS_TOML: {', '.join(missing)}.")
    SECRETS.parent.mkdir(exist_ok=True)
    SECRETS.touch(mode=0o600)
    SECRETS.write_text(text, encoding="utf-8")
    os.chdir(ROOT)  # Streamlit reads .streamlit/ from the current folder
    os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", "server.py", "--server.headless=true",
                              "--server.address=0.0.0.0", f"--server.port={os.environ['PORT']}"])


if __name__ == "__main__":
    main()
