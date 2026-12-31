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


def parse_td_pdf(pages: list[list[list[Word]]] | None, account_name: str = "", invert_sign: bool = False) -> ParseResult:
    """Turn what pdf_text.read_pdf returned into transactions."""
    if pages is None:
        raise UnreadableFileError("This PDF couldn't be read. It may be damaged, too long or password-protected.")
    if not any(pages):
        raise UnreadableFileError("This PDF has no text, so it's probably a scan. Download the statement from TD.")
    lines = [line for page in pages for line in page]
    start, end = _period(lines)
    if len({w[0] for line in lines for w in line if re.fullmatch(r"\d{4}-\d{7}", w[0])}) > 1:
        raise _refuse("it covers more than one account.")

    rows: list[dict] = []
    balance: int | None = None  # in cents, worked out from the transactions
    checked = True  # whether TD's own balance has confirmed every row so far
    for number, page in enumerate(pages, 1):
        text = " ".join(w[0] for line in page for w in line)
        if m := re.search(r"Page (\d+) of (\d+)", text):
            if (int(m[1]), int(m[2])) != (number, len(pages)):
                raise _refuse("some pages are missing.")
        head = next((i for i, line in enumerate(page) if [w[0].title() for w in line] == _HEADINGS), None)
        if head is None:
            continue
        _, withdrawals, deposits, dates, _ = page[head]
        for line in page[head + 1:]:
            if line[0][0].startswith("Account/Transaction"):
                break
            description = " ".join(w[0] for w in line if w[2] <= withdrawals[1])
            out = [w[0] for w in line if withdrawals[1] < w[2] <= deposits[1]]
            into = [w[0] for w in line if deposits[1] < w[2] <= dates[1]]
            when = [w[0] for w in line if dates[1] < w[2] and w[1] < dates[2]]
            shown = "".join(w[0] for w in line if w[1] >= dates[2])
            amounts = [_cents("".join(cell)) if cell else None for cell in (out, into)]
            printed = _cents(shown)
            if description == "Total" or (not description and not when):  # TD sometimes leaves the label out
                break
            if description in ("STARTING BALANCE", "BALANCE FORWARD", "CLOSING BALANCE"):
                if printed is None or (balance is not None and printed != balance):
                    raise _refuse("the balances between pages don't match.")
                balance, checked = printed, True
                continue
            if rows and len(description.split()) == len(line):  # only text: the description above continues
                rows[-1]["description"] += f" {description}"
                continue
            if balance is None or not description or not when or (amounts[0] is None) == (amounts[1] is None):
                raise _refuse("a row couldn't be read.")
            cents = amounts[1] if amounts[0] is None else -amounts[0]
            balance += cents
            checked = bool(shown)
            if shown and printed != balance:
                raise _refuse("its transactions don't add up to the balance TD printed.")
            rows.append({"date": _row_date("".join(when), start, end), "description": description, "amount": cents / 100})
    if balance is None:
        raise UnreadableFileError(_NOT_TD)
    if not rows:
        raise UnreadableFileError("This statement has no transactions.")
    if not checked:
        raise _refuse("its last transactions have no balance to check them against.")

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    if invert_sign:
        df["amount"] = -df["amount"]
    return ParseResult(df.assign(account=account_name, source_format=SOURCE_FORMAT), SOURCE_FORMAT, [_OVERLAP])
