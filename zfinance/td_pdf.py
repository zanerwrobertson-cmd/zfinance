"""Read TD Canada chequing and savings statements (PDF).

A PDF has no columns, only text at positions, so a misread could swap deposits and withdrawals.
TD prints a running balance after each day: every one must match, or the file is refused.
"""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

from .importers import ParseResult, UnreadableFileError
from .pdf_text import Word

SOURCE_FORMAT = "TD statement (PDF)"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
_MONTH = f"({'|'.join(MONTHS)})"
_PERIOD = re.compile(rf"{_MONTH} ?(\d\d)/(\d\d) ?- ?{_MONTH} ?(\d\d)/(\d\d)")
_AMOUNT = re.compile(r"(\d{1,3}(?:,\d{3})*|\d+)?\.(\d\d)(OD)?")
_HEADINGS = ["Description", "Withdrawals", "Deposits", "Date", "Balance"]
_NOT_TD = "This isn't a TD chequing or savings statement. Only those PDFs can be imported; otherwise use a CSV export."
_OVERLAP = ("Don't also import a CSV for the same dates. TD can word descriptions differently there, "
            "so repeats might not be spotted.")


def _cents(text: str) -> int | None:
    m = _AMOUNT.fullmatch(text)
    if not m:
        return None
    cents = int((m[1] or "0").replace(",", "")) * 100 + int(m[2])
    return -cents if m[3] else cents


def _refuse(why: str) -> UnreadableFileError:
    return UnreadableFileError(f"Nothing was imported from this statement: {why} Use a CSV export instead.")


def _period(lines: list[list[Word]]) -> tuple[date, date]:
    for line in lines:
        if m := _PERIOD.search(" ".join(w[0] for w in line)):
            try:
                return (date(2000 + int(m[3]), MONTHS.index(m[1]) + 1, int(m[2])),
                        date(2000 + int(m[6]), MONTHS.index(m[4]) + 1, int(m[5])))
            except ValueError:
                break
    raise UnreadableFileError(_NOT_TD)


def _row_date(text: str, start: date, end: date) -> date:
    """TD prints no year on rows (DEC31, JAN02), so take the one that falls in the statement period."""
    if m := re.fullmatch(rf"{_MONTH}(\d\d)", text):
        for year in {start.year, end.year}:
            try:
                day = date(year, MONTHS.index(m[1]) + 1, int(m[2]))
            except ValueError:
                continue
            if start <= day <= end:
                return day
    raise _refuse("a date couldn't be read.")
