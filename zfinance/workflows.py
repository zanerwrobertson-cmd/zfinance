"""App workflows that touch the store, kept out of the UI so they can be tested."""

from __future__ import annotations

import pandas as pd

from .categorizer import Categorizer, evaluate
from .db import Store


def import_files(store: Store, files: list[pd.DataFrame]) -> tuple[int, int]:
    """Add parsed files, all or nothing. Returns (inserted, skipped_as_duplicate).

    Repeats within one file are genuine purchases, but rows shared by overlapping files are not,
    so each file is hashed on its own before they are combined.
    """
    rows = pd.concat(files, ignore_index=True)
    hashes = pd.Series([h for df in files for h in store._hashes(df)], dtype=str)
    inserted, _ = store.add_transactions(rows[~hashes.duplicated()])
    return inserted, len(rows) - inserted


def retrain(store: Store) -> str:
    """Fit on user labels, predict everything not user-labelled, log CV scores."""
    df = store.transactions()
    labeled = df[df["label_source"] == "user"]
    ok, msg = Categorizer.can_train(labeled)
    if not ok:
        return msg
    model = Categorizer().fit(labeled)
    todo = df[df["label_source"] != "user"]
    cats, confs = model.predict(todo)
    store.set_predictions(todo["id"].tolist(), cats, confs)
    try:
        rep = evaluate(labeled)
        store.log_model_run(len(labeled), rep.unseen_merchant_accuracy, rep.unseen_merchant_macro_f1)
    except ValueError:
        store.log_model_run(len(labeled), None, None)
    return f"Trained on {len(labeled)} labels, categorized {len(todo)} transactions."
