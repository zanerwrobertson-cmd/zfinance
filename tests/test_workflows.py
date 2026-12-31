from datetime import date

import pandas as pd
import pytest

from zfinance import db
from zfinance.db import Store
from zfinance.importers import parse_csv
from zfinance.synth import DEFAULT_END, generate
from zfinance.workflows import import_files, retrain


def test_retrain_predicts_unlabelled_rows(tmp_path):
    store = Store(tmp_path / "t.db")
    df = generate()
    df.loc[df["date"] >= df["date"].min() + pd.DateOffset(months=2), "category"] = None
    store.add_transactions(df)
    assert retrain(store).startswith("Trained on")
    sources = store.transactions()["label_source"].value_counts()
    assert sources["user"] == df["category"].notna().sum()
    assert sources["model"] == df["category"].isna().sum()
    assert len(store.model_runs()) == 1


def test_benchmark_data_has_a_fixed_end():
    assert DEFAULT_END == date(2026, 9, 30)
    assert generate()["date"].max().strftime("%Y-%m") == "2026-09"


def test_overlapping_files_imported_together_are_deduplicated(tmp_path):
    head, coffee = "Date,Description,Amount\n", "2026-01-31,CAFE,-2.10\n"
    january = parse_csv(head + "2026-01-02,METRO,-5.00\n" + coffee * 2).df  # two real coffees that day
    february = parse_csv(head + coffee * 2 + "2026-02-03,ESSO,-40.00\n").df
    store = Store(tmp_path / "t.db")
    assert import_files(store, [january, february]) == (4, 2)


def test_files_over_the_limit_together_save_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "MAX_TRANSACTIONS", 3)
    head = "Date,Description,Amount\n"
    files = [parse_csv(head + f"2026-0{m}-02,METRO,-5.00\n2026-0{m}-03,ESSO,-9.00\n").df for m in (1, 2)]
    store = Store(tmp_path / "t.db")
    with pytest.raises(db.TooManyTransactions):
        import_files(store, files)
    assert store.transactions().empty
