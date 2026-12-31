"""Get the words and their positions out of an uploaded PDF.

Reading happens in a separate process, because a hostile PDF can hang or crash the reader.
Keep pandas out of this file: it would slow the process down and use up its memory limit.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from ctypes import c_double
from pathlib import Path
from threading import Semaphore

import pypdfium2 as pdfium
import pypdfium2.raw as raw

READ_SECONDS = 10
MAX_PAGES = 30
MAX_CHARS_PER_PAGE = 20_000
MAX_MEMORY = 512 * 1024**2

Word = tuple[str, float, float]  # text, left edge, right edge
_two_at_once = Semaphore(2)  # shared by all users, so PDFs can't use up the server


def read_pdf(data: bytes) -> list[list[list[Word]]] | None:
    """Pages of lines of words, or None if the file can't be read."""
    env = {k: v for k, v in os.environ.items() if k != "STREAMLIT_SECRETS_TOML"}
    try:
        with _two_at_once:
            done = subprocess.run([sys.executable, "-m", "zfinance.pdf_text"], input=data, capture_output=True,
                                  timeout=READ_SECONDS, check=True, env=env, cwd=Path(__file__).parent.parent)
        return json.loads(done.stdout)
    except (subprocess.SubprocessError, ValueError):
        return None


def extract(data: bytes) -> list[list[list[Word]]]:
    """Pages of lines of words, top to bottom and left to right. Only run this through read_pdf."""
    pages = []
    pdf = pdfium.PdfDocument(data)
    if len(pdf) > MAX_PAGES:
        raise ValueError("too many pages")
    for page in pdf:
        text = page.get_textpage()
        if text.count_chars() > MAX_CHARS_PER_PAGE:
            raise ValueError("too much text")
        words: list[list] = []  # text, left, right, baseline
        joined = False
        for i in range(text.count_chars()):
            char = chr(raw.FPDFText_GetUnicode(text, i))
            if char.isspace() or not char.isprintable():
                joined = False
                continue
            left, _, right, _ = text.get_charbox(i, loose=True)  # loose: a narrow 1 leaves no gap
            x, y = c_double(), c_double()
            raw.FPDFText_GetCharOrigin(text, i, x, y)
            last = words[-1] if words else None
            if joined and abs(last[3] - y.value) < 1 and -1 < left - last[2] < 2:
                last[0] += char
                last[2] = right
            else:
                words.append([char, left, right, y.value])
            joined = True
        lines: list[tuple[float, list[Word]]] = []
        for word, left, right, y in sorted(words, key=lambda w: -w[3]):
            if not lines or lines[-1][0] - y > 3:
                lines.append((y, []))
            if not any(w[0] == word and abs(w[1] - left) < 1 for w in lines[-1][1]):  # bold is printed twice
                lines[-1][1].append((word, left, right))
        pages.append([sorted(line, key=lambda w: w[1]) for _, line in lines])
    return pages


if __name__ == "__main__":
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MAX_MEMORY, MAX_MEMORY))
    except ImportError:  # Windows has no memory limit; the time limit still applies
        pass
    print(json.dumps(extract(sys.stdin.buffer.read())))
