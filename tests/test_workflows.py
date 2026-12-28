from datetime import date

import pandas as pd

from zfinance.db import Store
from zfinance.synth import DEFAULT_END, generate
from zfinance.workflows import retrain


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
