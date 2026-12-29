import os
import subprocess
import sys
from pathlib import Path

import pytest

START = Path(__file__).resolve().parent.parent / "start.py"
VALID = 'client_secret = "hunter2"'


# Every case must stop before start.py writes the real secrets file.
@pytest.mark.parametrize("env, message", [
    ({}, "not set"),
    ({"STREAMLIT_SECRETS_TOML": 'client_secret = "hunter2","hunter2"'}, "not valid TOML"),
    ({"STREAMLIT_SECRETS_TOML": VALID, "RAILWAY_PROJECT_ID": "p"}, "Mount a Railway volume"),
    ({"STREAMLIT_SECRETS_TOML": VALID, "RAILWAY_PROJECT_ID": "p", "RAILWAY_VOLUME_MOUNT_PATH": "/data"},
     "Mount a Railway volume"),
])
def test_bad_setup_stops_without_printing_secrets(env, message):
    base = {k: v for k, v in os.environ.items() if not k.startswith(("RAILWAY_", "STREAMLIT_"))}
    r = subprocess.run([sys.executable, START], env=base | env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 1
    assert message in r.stderr
    assert "hunter2" not in r.stdout + r.stderr
