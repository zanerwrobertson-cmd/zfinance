"""zfinance Streamlit app. Run with: streamlit run app.py"""

from __future__ import annotations

import sys
from functools import partial
from urllib.parse import urlsplit

import pandas as pd
import plotly.express as px
import streamlit as st
from streamlit import runtime
from streamlit.runtime.context import _get_client_context

from zfinance import CATEGORIES, workflows
from zfinance.accounts import delete_account, end_sessions, missing_auth, user_db, valid_login
from zfinance.analytics import budget_status, category_by_month, detect_recurring, monthly_summary
from zfinance.categorizer import propagate_labels
from zfinance.db import DEFAULT_DB, Store, TooManyTransactions, is_this_computer
from zfinance.importers import (
    ImportFormatError, ParseResult, UnreadableFileError, escape_formula, parse_csv,
    parse_mapped, preview_rows,
)
from zfinance.pdf_text import read_pdf
from zfinance.td_pdf import parse_td_pdf

if not runtime.exists():  # plain `python app.py`, where st.stop() doesn't stop anything
    sys.exit("zfinance can't run with `python app.py`. Use `python start.py` when hosted, "
             "or `streamlit run app.py` on your own computer.")

st.set_page_config(page_title="zfinance", layout="wide")


def open_store() -> Store:
    """The signed-in user's store. Stops at the login page for anyone else."""
    try:
        auth = st.secrets.get("auth")
    except FileNotFoundError:  # no secrets.toml
        auth = None
    if auth is None:  # no login set up: only the person at this computer gets in
        # Not st.context.ip_address: it returns None both for localhost and for an unknown client.
        client = _get_client_context()
        headers = st.context.headers
        if client and is_this_computer(client.remote_ip, headers.get_all("X-Forwarded-For"),
                                       headers.get("Origin", "")):
            return Store()
        st.error("Login isn't set up, so this app only opens on the computer running it. "
                 "See Deploying in the README.")
        st.stop()
    if missing := missing_auth(auth):
        st.error(f"Login isn't fully set up. Missing or unsafe in the secrets: {', '.join(missing)}.")
        st.stop()
    url = urlsplit(auth["redirect_uri"])
    if url.scheme != "https" and url.hostname != "localhost":
        st.error("Login needs HTTPS: redirect_uri must start with https://.")
        st.stop()
    if st.user.is_logged_in:
        if valid_login(st.user.to_dict()):
            return Store(user_db(st.user.sub))
        st.logout()  # Streamlit's cookie lasts 30 days, longer than the login it holds
        st.stop()
    st.title("zfinance")
    st.write("Log in to see your finances.")
    st.button("Continue with Google", type="primary", on_click=st.login, args=["google"])
    st.button("Use a passkey or password", on_click=st.login, args=["email"])
    st.stop()


store = open_store()
signed_in = store.path != DEFAULT_DB


def log_out() -> None:
    end_sessions(st.user.sub)
    st.logout()


def retrain() -> None:
    st.info(workflows.retrain(store))


def import_parsed(files: dict[str, pd.DataFrame]) -> None:
    """Import files, given as uploaded file id -> parsed rows."""
    try:
        inserted, skipped = workflows.import_files(store, list(files.values()))
    except TooManyTransactions as e:
        st.error(f"{e}")
        return
    st.success(f"Imported {inserted} transactions ({skipped} duplicates skipped).")
    # Files stay listed, so without this the next import would save them again under a changed account name.
    st.session_state.setdefault("imported", set()).update(files)
    if inserted:
        retrain()


def safe(df: pd.DataFrame) -> pd.DataFrame:
    """For display: every table on the page can be downloaded as a CSV."""
    return df.apply(lambda column: column.map(escape_formula) if column.dtype == object else column)


@st.cache_data(scope="session", show_spinner="Reading PDF...")  # session: never shared between users
def pdf_words(data: bytes):
    return read_pdf(data)


def with_date_order(file_id: str, parse) -> ParseResult | None:
    """Parse a file, asking which comes first if its dates could be read either way."""
    res = parse()
    if not res.ambiguous_dates:
        return res
    order = st.radio("These dates could be read two ways. Which number comes first?", ["Month", "Day"],
                     index=None, horizontal=True, key=f"date-order-{file_id}")
    return parse(day_first=order == "Day") if order else None


# ---------------- pages ----------------


def map_columns(up, account: str, invert: bool) -> None:
    """Import one file whose columns couldn't be detected, using the columns the user picks."""
    data, key = up.getvalue(), up.file_id
    rows = preview_rows(data)
    st.dataframe(safe(pd.DataFrame(rows)), width="stretch", key=f"rows-{key}")
    width = max(len(r) for r in rows)
    cols = list(range(width))
    c1, c2, c3, c4 = st.columns(4)
    date_col = c1.selectbox("Date column", cols, 0, key=f"date-{key}")
    desc_col = c2.selectbox("Description column", cols, min(1, width - 1), key=f"desc-{key}")
    amt_col = c3.selectbox("Amount column", cols, min(2, width - 1), key=f"amount-{key}")
    skip = c4.number_input("Skip rows", 0, 20, 0, key=f"skip-{key}")
    res = with_date_order(key, partial(parse_mapped, data, date_col, desc_col, amt_col, int(skip), account, invert))
    if res and st.button("Import with this mapping", type="primary", key=f"import-{key}"):
        if res.df.empty:
            st.error("No rows parsed with that mapping.")
        else:
            import_parsed({key: res.df})


def page_import():
    st.header("Import")
    ups = st.file_uploader("Bank CSV exports or TD chequing statements (PDF)", type=["csv", "pdf"],
                           accept_multiple_files=True)
    account = st.text_input("Account name for the files above (import each account separately)", "Chequing")
    invert = st.toggle("Invert sign (use if spending shows up as positive)")

    ready, waiting = {}, False
    for up in ups:
        with st.container(border=True):
            st.text(up.name)
            if up.file_id in st.session_state.get("imported", ()):
                st.caption("Already imported.")
                continue
            try:
                if up.name.lower().endswith(".pdf"):
                    parse = partial(parse_td_pdf, pdf_words(up.getvalue()))
                else:
                    parse = partial(parse_csv, up.getvalue())
                res = with_date_order(
                    up.file_id, partial(parse, account_name=account, invert_sign=invert))
                if res is None:
                    waiting = True
                    continue
                st.caption(f"Detected format: {res.source_format}. {len(res.df)} transactions.")
                for w in res.warnings:
                    st.warning(w)
                st.dataframe(safe(res.df.head(20)), width="stretch", key=f"preview-{up.file_id}")
                ready[up.file_id] = res.df
            except UnreadableFileError as e:
                st.error(f"{e}")
            except ImportFormatError as e:
                st.error(f"{e}")
                map_columns(up, account, invert)
    if waiting:
        st.info("Answer the date question above to import.")
    elif ready and st.button("Import these transactions", type="primary"):
        import_parsed(ready)
        if left := len({up.file_id for up in ups} - st.session_state.get("imported", set())):
            st.warning(f"Files not imported: {left}. See the list above.")

    st.divider()
    st.subheader("Your data")
    if st.button("Delete all transactions"):
        store.clear()
        st.session_state.pop("imported", None)
        st.success("Cleared.")


def page_review():
    st.header("Review")
    df = store.transactions()
    if df.empty:
        st.info("Import some transactions first.")
        return
    queue = df[df["label_source"] != "user"].sort_values("confidence", na_position="first")
    c1, c2, c3 = st.columns(3)
    c1.metric("To review", len(queue))
    c2.metric("User labelled", int((df["label_source"] == "user").sum()))
    runs = store.model_runs()
    if not runs.empty and pd.notna(runs["cv_macro_f1"].iloc[-1]):
        c3.metric("Unseen-merchant macro-F1", f"{runs['cv_macro_f1'].iloc[-1]:.2f}")

    if c1.button("Retrain model"):
        retrain()
        st.rerun()
    if queue.empty:
        st.success("Nothing to review.")
        return

    n = st.slider("Rows to show", 10, 200, 50)
    shown = queue.head(n)[["id", "date", "description", "amount", "category", "confidence"]]
    select_all = st.checkbox("Select all", help="Tick confirm on every row shown")
    shown = safe(shown).assign(confirm=select_all)
    edited = st.data_editor(
        shown,
        hide_index=True,
        width="stretch",
        disabled=["id", "date", "description", "amount", "confidence"],
        column_config={
            "category": st.column_config.SelectboxColumn(options=CATEGORIES),
            "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
            "confirm": st.column_config.CheckboxColumn(help="Accept this category as a label"),
        },
    )
    same_merchant = st.checkbox("Apply each label to every transaction from the same merchant", True)

    if st.button("Save labels", type="primary"):
        changed = edited[(edited["category"] != shown["category"].values) | edited["confirm"]]
        changed = changed[changed["category"].notna()]
        labels = dict(zip(changed["id"], changed["category"]))
        if same_merchant:
            labels = propagate_labels(df, labels)
        store.set_labels(labels)
        st.success(f"Saved {len(labels)} labels. Retrain to update predictions.")


def page_dashboard():
    st.header("Dashboard")
    df = store.transactions()
    df = df[df["category"].notna()]
    if df.empty:
        st.info("No categorized transactions yet.")
        return

    ms = monthly_summary(df)
    last = ms.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Income ({last['month']})", f"${last['income']:,.0f}")
    c2.metric("Spending", f"${last['spending']:,.0f}")
    c3.metric("Net", f"${last['net']:,.0f}")
    c4.metric("Savings rate", "—" if pd.isna(last["savings_rate"]) else f"{last['savings_rate']:.0%}")

    long = ms.melt("month", ["income", "spending"], "type", "value")
    st.plotly_chart(px.bar(long, x="month", y="value", color="type", barmode="group",
                           title="Income vs spending"), width="stretch")
    st.plotly_chart(px.line(ms, x="month", y="savings_rate", markers=True, title="Savings rate")
                    .update_yaxes(tickformat=".0%"), width="stretch")

    cbm = category_by_month(df)
    left, right = st.columns(2)
    left.plotly_chart(px.bar(cbm, x="month", y="spend", color="category", title="Spending by category"),
                      width="stretch")
    month = right.selectbox("Month", sorted(cbm["month"].unique(), reverse=True))
    right.plotly_chart(px.pie(cbm[(cbm["month"] == month) & (cbm["spend"] > 0)], names="category", values="spend", hole=0.4),
                       width="stretch")

    st.subheader("Recurring charges")
    rec = detect_recurring(df)
    if rec.empty:
        st.caption("None detected.")
    else:
        st.metric("Total per year", f"${rec['annual_cost'].sum():,.0f}")
        st.dataframe(safe(rec), hide_index=True, width="stretch")


def page_budgets():
    st.header("Budgets")
    budgets = store.budgets()
    spend_cats = [c for c in CATEGORIES if c not in ("Income", "Transfer")]
    table = pd.DataFrame({"category": spend_cats, "monthly_limit": [budgets.get(c) for c in spend_cats]})
    edited = st.data_editor(
        table, hide_index=True, disabled=["category"],
        column_config={"monthly_limit": st.column_config.NumberColumn(min_value=0, format="$%.2f")},
    )
    if st.button("Save budgets"):
        for r in edited.itertuples():
            store.set_budget(r.category, None if pd.isna(r.monthly_limit) else r.monthly_limit)
        st.rerun()

    if not budgets:
        st.info("Set a limit above to track a category.")
        return
    df = store.transactions()
    df = df[df["category"].notna()]
    if df.empty:
        return
    months = sorted(df["date"].dt.to_period("M").astype(str).unique(), reverse=True)
    month = st.selectbox("Month", months)
    status = budget_status(df, budgets, month)
    st.dataframe(
        status, hide_index=True, width="stretch",
        column_config={
            "limit": st.column_config.NumberColumn(format="$%.2f"),
            "spent": st.column_config.NumberColumn(format="$%.2f"),
            "remaining": st.column_config.NumberColumn(format="$%.2f"),
            "projected": st.column_config.NumberColumn("projected month-end", format="$%.2f"),
            "pct_used": st.column_config.ProgressColumn("used", min_value=0, max_value=1, format="percent"),
        },
    )
    over = status[~status["on_track"]]
    for r in over.itertuples():
        st.warning(f"{r.category}: on pace for ${r.projected:,.0f} against a ${r.limit:,.0f} limit.")


def page_account():
    st.header("Account")
    st.write("zfinance stores what you import, your labels and your budgets. Your login, including "
             "your email address, is kept by Auth0.")
    st.subheader("Delete account")
    sure = st.checkbox("Permanently delete my login and all my data. This can't be undone.")
    if st.button("Delete my account", disabled=not sure):
        try:
            delete_account(store.path, st.user.sub, st.secrets["auth"][st.user.provider])
        except OSError:
            st.error("Couldn't finish deleting your account. Log in again and retry.")
        else:
            st.logout()


pages = {"Import": page_import, "Review": page_review, "Dashboard": page_dashboard, "Budgets": page_budgets}
if signed_in:
    pages["Account"] = page_account
    st.sidebar.button("Log out", on_click=log_out, help="Logs you out on all your devices")
choice = st.sidebar.radio("zfinance", list(pages))
pages[choice]()
