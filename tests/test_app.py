from pathlib import Path
from types import SimpleNamespace

import streamlit as st
from streamlit.testing.v1 import AppTest

from zfinance.db import Store

SOURCE = (Path(__file__).parent.parent / "app.py").read_text(encoding="utf-8")
HEAD = "Date,Description,Amount\n"


def _file(name, text):
    return SimpleNamespace(name=name, file_id=name, getvalue=lambda: text.encode())


def test_files_already_imported_are_not_saved_again_under_another_account(tmp_path, monkeypatch):
    path = str(tmp_path / "t.db")
    uploads = [_file("chequing.csv", HEAD + "2026-01-02,METRO,-5.00\n"), _file("broken.csv", "")]
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: uploads)
    source = SOURCE.replace("if not runtime.exists():", "if False:").replace("= open_store()", f"= Store({path!r})")
    page = AppTest.from_string(source, default_timeout=20).run()

    def press_import():
        next(b for b in page.button if b.label == "Import these transactions").click()
        page.run()
        assert not page.exception

    press_import()
    assert "Files not imported: 1" in page.warning[0].value

    uploads.append(_file("visa.csv", HEAD + "2026-01-09,ESSO,-9.00\n"))
    page.text_input[0].set_value("Visa")
    page.run()
    press_import()
    saved = Store(path).transactions()
    assert sorted(zip(saved["description"], saved["account"])) == [("ESSO", "Visa"), ("METRO", "Chequing")]
