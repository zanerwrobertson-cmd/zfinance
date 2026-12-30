import pandas as pd

from zfinance.analytics import budget_status, category_by_month, monthly_summary


def _txns(*rows):
    df = pd.DataFrame(rows, columns=["date", "amount", "category"])
    return df.assign(date=pd.to_datetime(df["date"]))


def test_refund_reduces_spending_instead_of_counting_as_income():
    df = _txns(("2026-01-02", -100, "Shopping"), ("2026-01-09", 100, "Shopping"), ("2026-01-10", -20, "Dining"),
               ("2026-01-15", 500, "Income"), ("2026-01-20", 50, "Transfer"))
    month = monthly_summary(df).iloc[0]
    assert (month["income"], month["spending"], month["net"]) == (500, 20, 480)
    assert category_by_month(df).set_index("category")["spend"].to_dict() == {"Dining": 20, "Shopping": 0}
    status = budget_status(df, {"Shopping": 50}, "2026-01").iloc[0]
    assert status["spent"] == 0 and status["on_track"]
