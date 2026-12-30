import pandas as pd
import pytest

from zfinance import categorizer
from zfinance.categorizer import Categorizer, MerchantMemory, evaluate, propagate_labels
from zfinance.normalize import normalize_description
from zfinance.synth import generate


@pytest.fixture(scope="module")
def labeled():
    df = generate(months=6, seed=1)
    df["clean_desc"] = df["description"].map(normalize_description)
    df["id"] = range(len(df))
    return df


def test_can_train_requires_enough_labels(labeled):
    ok, _ = Categorizer.can_train(labeled.head(5))
    assert not ok
    one_class = labeled[labeled["category"] == labeled["category"].iloc[0]].head(20)
    ok, _ = Categorizer.can_train(one_class)
    assert not ok
    with pytest.raises(ValueError):
        Categorizer().fit(labeled.head(5))


def test_fit_predict_on_seen_merchants(labeled):
    model = Categorizer().fit(labeled)
    cats, confs = model.predict(labeled)
    assert len(cats) == len(labeled)
    assert all(0 <= c <= 1 for c in confs)
    assert (pd.Series(cats) == labeled["category"].values).mean() > 0.95


def test_merchant_memory_uses_latest_label(labeled):
    df = labeled.copy()
    target = df["clean_desc"].iloc[0]
    df.loc[df.index[-1], ["clean_desc", "category"]] = [target, "Other"]
    model = Categorizer().fit(df)
    cats, confs = model.predict(df[df["clean_desc"] == target])
    assert set(cats) == {"Other"}
    assert min(confs) >= 0.99


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        Categorizer().predict(pd.DataFrame({"clean_desc": ["x"], "amount": [-1.0]}))


def test_evaluate_reports_leakage_gap(labeled):
    # The random split needs >= 2 examples per class; rare synthetic classes vary by seed.
    counts = labeled["category"].value_counts()
    common = labeled[labeled["category"].isin(counts[counts >= 3].index)]
    rep = evaluate(common, n_splits=3)
    assert rep.n_labels == len(common)
    # Random split leaks merchants across folds, so it should beat unseen-merchant accuracy.
    assert rep.random_split_accuracy > rep.unseen_merchant_accuracy


def _memory(rows):
    return MerchantMemory.from_labels(pd.DataFrame(rows, columns=["id", "clean_desc", "category"]))


def test_memory_falls_back_to_merchant_key():
    mem = _memory([(1, "second cup london", "Dining")])
    assert mem.lookup("second cup st thomas") == ("Dining", "key")


def test_memory_skips_key_with_conflicting_labels():
    mem = _memory([(1, "e transfer landlord", "Rent"), (2, "e transfer jane", "Other")])
    assert mem.lookup("e transfer bob") == (None, None)


def test_memory_exact_match_beats_key():
    # The key "second cup" is ambiguous, but each exact string still has its own label.
    mem = _memory([(1, "second cup london", "Dining"), (2, "second cup beans", "Groceries")])
    assert mem.lookup("second cup beans") == ("Groceries", "exact")
    assert mem.lookup("second cup london") == ("Dining", "exact")
    assert mem.lookup("second cup st thomas") == (None, None)


def test_propagate_labels_uses_same_rule_as_memory():
    df = pd.DataFrame(
        [(1, "second cup london", None, None), (2, "second cup st thomas", None, None),
         (3, "second cup london", None, None), (4, "e transfer landlord", "Rent", "user"),
         (5, "e transfer jane", None, None), (6, "e transfer bob", None, None)],
        columns=["id", "clean_desc", "category", "label_source"],
    )
    assert propagate_labels(df, {1: "Dining"}) == {1: "Dining", 3: "Dining", 2: "Dining"}
    # "e transfer" would hold Rent and Other, so the key doesn't spread to bob.
    assert propagate_labels(df, {5: "Other"}) == {5: "Other"}


def test_predict_with_source_reports_memory_and_model(labeled):
    model = Categorizer().fit(labeled)
    seen = labeled["clean_desc"].iloc[0]
    test = pd.DataFrame({"clean_desc": [seen, "zzqx unknown shop"], "amount": [-10.0, -10.0]})
    cats, confs, sources = model.predict_with_source(test)
    assert sources == ["exact", "model"]
    assert (cats, confs) == tuple(model.predict(test))


def test_training_is_capped_but_memory_keeps_every_label(labeled, monkeypatch):
    monkeypatch.setattr(categorizer, "MAX_TRAINING_ROWS", 60)
    rows = categorizer.limit_training_rows(labeled)
    assert len(rows) <= 60 and set(rows["category"]) == set(labeled["category"])
    model = Categorizer().fit(labeled)
    assert set(model.memory.exact) == set(labeled["clean_desc"])
