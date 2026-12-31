import re

import pytest

from zfinance import pdf_text
from zfinance.importers import UnreadableFileError
from zfinance.pdf_text import read_pdf
from zfinance.td_pdf import parse_td_pdf

HEAD = "Description Withdrawals Deposits Date Balance"
# What each line of a made-up statement says: description, withdrawal, deposit, date, balance.
PAGE_1 = [
    ("STARTING BALANCE", "", "", "DEC31", "100.00"),
    ("COFFEE 12.50 _F", "4.50", "", "DEC31", "95.50"),
    ("E-TRANSFER ***abc", "", "1,111.11", "JAN02", ""),
    ("GROCER _F", "200.00", "", "JAN02", "1,006.61"),
    ("Total", "204.50", "1,111.11", "", ""),
]
PAGE_2 = [
    ("BALANCE FORWARD", "", "", "JAN02", "1,006.61"),
    ("RENT", "1,010.00", "", "JAN05", "3.39OD"),
    ("Total", "1,010.00", "0.00", "", ""),
]


def _pdf(*pages, period="DEC 31/25 - JAN 30/26", account="1234-7654321"):
    """A minimal PDF in Courier, whose fixed width (4.8 at size 8) makes right-aligned columns easy."""
    objects = ["<</Type/Catalog/Pages 2 0 R>>", "", "<</Type/Font/Subtype/Type1/BaseFont/Courier>>"]
    kids = []
    for number, rows in enumerate(pages, 1):
        texts = [(426, 550, period), (154, 530, account), (453, 530, f"Page {number} of {len(pages)}")]
        texts += [(x, 500, word) for x, word in zip((108, 229, 339, 420, 480), HEAD.split())]
        for i, (description, out, into, when, balance) in enumerate(rows):
            y = 490 - 10 * i
            right = [(edge - 4.8 * len(cell), y, cell) for edge, cell in ((306, out), (405, into), (534, balance)) if cell]
            texts += [(69, y, description), *right, *([(417, y, when)] if when else [])]
        stream = "".join(f"BT /F 8 Tf {x} {y} Td ({text}) Tj ET\n" for x, y, text in texts)
        objects.append(f"<</Length {len(stream)}>>stream\n{stream}endstream")
        objects.append(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents {len(objects)} 0 R"
                       "/Resources<</Font<</F 3 0 R>>>>>>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<</Type/Pages/Count {len(kids)}/Kids[{' '.join(kids)}]>>"
    body = "%PDF-1.4\n" + "".join(f"{i} 0 obj{o}endobj\n" for i, o in enumerate(objects, 1))
    offsets = [m.start() for m in re.finditer(r"^\d+ 0 obj", body, re.M)]
    xref = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    return (f"{body}xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{xref}"
            f"trailer<</Size {len(objects) + 1}/Root 1 0 R>>\nstartxref\n{len(body)}\n%%EOF").encode()


def _parse(*pages, **kwargs):
    return parse_td_pdf(read_pdf(_pdf(*pages, **kwargs)), "Chequing").df


def test_reads_a_statement_across_pages_and_new_year():
    df = _parse(PAGE_1, PAGE_2)
    assert df["amount"].tolist() == [-4.50, 1111.11, -200.00, -1010.00]
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == ["2025-12-31", "2026-01-02", "2026-01-02", "2026-01-05"]
    assert df["description"].tolist() == ["COFFEE 12.50 _F", "E-TRANSFER ***abc", "GROCER _F", "RENT"]


def _swap(page, row, **cells):
    names = ["description", "out", "into", "when", "balance"]
    changed = [cells.get(name, old) for name, old in zip(names, page[row])]
    return [*page[:row], tuple(changed), *page[row + 1:]]


@pytest.mark.parametrize("pages, why", [
    ([_swap(PAGE_1, 1, out="4.51"), PAGE_2], "add up"),
    ([_swap(PAGE_1, 2, into="", out="1,111.11"), PAGE_2], "add up"),  # wrong column
    ([PAGE_1[:2] + PAGE_1[3:], PAGE_2], "add up"),  # missing row
    ([PAGE_1, _swap(PAGE_2, 0, balance="1.00")], "between pages"),
    ([PAGE_1, _swap(PAGE_2, 1, balance="")], "no balance"),
    ([PAGE_1, _swap(PAGE_2, 1, out="", balance="")], "row couldn't be read"),
    ([PAGE_1, _swap(PAGE_2, 1, when="FEB05")], "date"),
], ids=["wrong amount", "wrong column", "missing row", "missing page", "unchecked", "no amount", "outside period"])
def test_refuses_anything_it_cannot_confirm(pages, why):
    with pytest.raises(UnreadableFileError, match=why):
        _parse(*pages)


def test_other_pdfs_are_refused():
    with pytest.raises(UnreadableFileError, match="isn't a TD"):
        _parse(PAGE_1, period="Some other document")
    for data in (b"", b"not a pdf", _pdf(PAGE_1)[:300], _pdf(*[PAGE_1] * (pdf_text.MAX_PAGES + 1))):
        with pytest.raises(UnreadableFileError, match="couldn't be read"):
            parse_td_pdf(read_pdf(data))


def test_a_pdf_that_hangs_is_stopped(monkeypatch):
    monkeypatch.setattr(pdf_text, "READ_SECONDS", 0.01)
    assert read_pdf(_pdf(PAGE_1)) is None


def test_other_layouts_td_has_used(monkeypatch):
    monkeypatch.setitem(globals(), "HEAD", HEAD.upper())
    page = [*PAGE_1[:3], ("FROM A FRIEND", "", "", "", ""), PAGE_1[3], ("CLOSING BALANCE", "", "", "JAN30", "1,006.61"),
            ("", "204.50", "1,111.11", "", ""), ("Overdraft limit", "", "", "", "")]
    df = _parse(page)
    assert df["amount"].tolist() == [-4.50, 1111.11, -200.00]
    assert df["description"].tolist() == ["COFFEE 12.50 _F", "E-TRANSFER ***abc FROM A FRIEND", "GROCER _F"]
    with pytest.raises(UnreadableFileError, match="don't match"):
        _parse([*page[:5], _swap(page, 5, balance="1.00")[5]])
